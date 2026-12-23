"""SAM 2.1 watermark segmentation with bidirectional, bounded-memory propagation."""

from __future__ import annotations

import gc
import importlib.util
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .cancellation import CancelToken
from .lasting_shape import SAMPLES, complete, find_lasting_shapes
from .masks import split_by_region
from .models import Region
from .overlay_locator import DrawnMask, OverlayLocator, overlay_detail

SAM_MODELS: dict[str, str] = {
    "tiny": "facebook/sam2.1-hiera-tiny",
    "small": "facebook/sam2.1-hiera-small",
    "base-plus": "facebook/sam2.1-hiera-base-plus",
    "large": "facebook/sam2.1-hiera-large",
}
DEFAULT_SAM_MODEL = "large"

# SAM 2 keeps every frame of a state in RAM as a 1024x1024 float tensor (~12 MB).
WINDOW_FRAMES = 160
# A tracked mask below this share of the prompt's area counts as a lost track.
MIN_AREA_RATIO = 0.4

TrackProgress = Callable[[int, int], None]


@dataclass(frozen=True)
class TrackSummary:
    """In how many frames SAM 2.1 needed help."""

    relocated: int = 0
    reused: int = 0
    # Frames without a mask of their own, which may show the overlay at a wrong place.
    doubtful: tuple[int, ...] = field(default=(), compare=False)


class SamUnavailableError(RuntimeError):
    """Raised when the optional SAM 2.1 dependencies are not installed."""


def sam_available() -> bool:
    return all(importlib.util.find_spec(name) is not None for name in ("torch", "sam2"))


def plan_windows(keyframe: int, frame_count: int, size: int) -> list[tuple[int, int, bool]]:
    """Return (start, end, reverse) windows that walk outwards from the keyframe.

    Neighbouring windows share one frame, whose mask seeds the next window.
    """
    if size < 2:
        raise ValueError("window size must be >= 2")
    if not 0 <= keyframe < frame_count:
        raise ValueError("keyframe must be inside the video")

    windows: list[tuple[int, int, bool]] = []
    start = keyframe
    while True:
        end = min(frame_count, start + size)
        windows.append((start, end, False))
        if end == frame_count:
            break
        start = end - 1

    end = keyframe + 1
    while end > 1:
        start = max(0, end - size)
        windows.append((start, end, True))
        end = start + 1
    return windows


class _OverlayTrack:
    """Decide on the final mask of one watermark for every frame of one direction."""

    def __init__(
        self,
        frame: np.ndarray,
        key_mask: np.ndarray,
        own: np.ndarray | None = None,
        lasting: np.ndarray | None = None,
    ) -> None:
        """``own`` is SAM 2.1's shape when ``key_mask`` was corrected by hand.

        ``lasting`` is the shape that stays in place in the whole video, if there is one.
        """
        key_mask = complete(key_mask, lasting)
        self.key_mask = key_mask
        self._lasting = lasting
        self._own = own
        self._minimum_area = int(key_mask.sum()) * MIN_AREA_RATIO
        self._locator = OverlayLocator(frame, key_mask)
        self.restart()

    def restart(self) -> None:
        self.mask = self.key_mask
        self._drawing = None if self._own is None else DrawnMask(self.key_mask, self._own)

    def update(self, detail: np.ndarray, tracked: np.ndarray, others: np.ndarray) -> str:
        """Set the mask from the tracker, the overlay's look, or the previous frame."""
        tracked = complete(tracked, self._lasting)
        lost = int(tracked.sum()) < self._minimum_area
        match = self._locator.locate(detail, others)
        if match is not None and (lost or self._locator.overrules(match, detail, tracked)):
            self.mask = match.mask
            return "relocated"
        if lost:
            return "reused"
        learned = tracked
        self.mask = tracked
        if self._drawing is not None and self._drawing.follow(tracked):
            # SAM 2.1 returns to its own idea of the shape after a few frames.
            learned = self._drawing.mask
            self.mask = self._drawing.complete(tracked)
        self._locator.learn(detail, learned)
        return "tracked"


class Sam21Segmenter:
    """Segment boxed watermarks on one keyframe and track them in both directions."""

    def __init__(self, model: str = DEFAULT_SAM_MODEL) -> None:
        if model not in SAM_MODELS:
            raise ValueError(f"sam_model must be one of: {', '.join(SAM_MODELS)}")
        self.model = model
        self._predictor: Any = None

    def segment(
        self,
        frame: np.ndarray,
        regions: Sequence[Region],
        lasting: Sequence[np.ndarray | None] | None = None,
    ) -> np.ndarray:
        """Return the uint8 mask SAM 2.1 finds for the boxes on a single frame.

        ``lasting`` completes it with the shapes from ``find_lasting_shapes``.
        """
        with self._inference(), self._state([frame]) as state:
            masks = self._prompt_boxes(state, 0, regions)
        shapes = lasting or [None] * len(masks)
        return _merge([complete(*pair) for pair in zip(masks, shapes, strict=True)])

    def track(
        self,
        frame_paths: Sequence[Path],
        keyframe: int,
        regions: Sequence[Region],
        output_dir: Path,
        *,
        key_mask: np.ndarray | None = None,
        own_mask: np.ndarray | None = None,
        on_progress: TrackProgress | None = None,
        cancel: CancelToken | None = None,
    ) -> TrackSummary:
        """Write one mask per frame and report how often tracking needed help.

        ``key_mask`` is the exact shape on the keyframe; without it, SAM 2.1 finds the
        shape inside the boxes, completed with the strokes that stay in place in the whole
        video. ``own_mask`` is what SAM 2.1 saw there before the correction.
        """
        output_dir.mkdir(parents=True, exist_ok=True)
        token = cancel or CancelToken()
        results: dict[str, set[int]] = {"tracked": set(), "relocated": set(), "reused": set()}
        done: set[int] = set()
        overlays: list[_OverlayTrack] = []
        lasting: list[np.ndarray | None] = [None] * len(regions)
        if key_mask is None:
            picks = np.linspace(0, len(frame_paths) - 1, min(SAMPLES, len(frame_paths)))
            lasting = find_lasting_shapes(
                (_read_frame(frame_paths[int(pick)]) for pick in picks), regions
            )

        with self._inference():
            for start, end, reverse in plan_windows(keyframe, len(frame_paths), WINDOW_FRAMES):
                token.raise_if_cancelled()
                frames = [_read_frame(path) for path in frame_paths[start:end]]
                prompt_index = (end - 1 if reverse else start) - start
                with self._state(frames) as state:
                    if not overlays:
                        overlays = self._first_overlays(
                            state,
                            frames[prompt_index],
                            prompt_index,
                            regions,
                            key_mask,
                            own_mask,
                            lasting,
                        )
                    else:
                        if start + prompt_index == keyframe:
                            for overlay in overlays:
                                overlay.restart()
                        self._prompt_masks(
                            state, prompt_index, [overlay.mask for overlay in overlays]
                        )

                    for local, masks in self._propagate(state, prompt_index, reverse):
                        token.raise_if_cancelled()
                        index = start + local
                        detail = overlay_detail(frames[local])
                        for number, overlay in enumerate(overlays):
                            others = _union(
                                [mask for other, mask in enumerate(masks) if other != number],
                                detail.shape,
                            )
                            results[overlay.update(detail, masks[number], others)].add(index)
                        merged = _merge([overlay.mask for overlay in overlays])
                        _write_mask(output_dir / f"{index:06d}.png", merged)
                        done.add(index)
                        if on_progress is not None:
                            on_progress(len(done), len(frame_paths))
        reused = results["reused"]
        return TrackSummary(len(results["relocated"]), len(reused), tuple(sorted(reused)))

    def close(self) -> None:
        """Release GPU memory so ProPainter can use it."""
        if self._predictor is None:
            return
        import torch  # type: ignore[import-not-found, unused-ignore]

        self._predictor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load(self) -> Any:
        if self._predictor is None:
            if not sam_available():
                raise SamUnavailableError(
                    'SAM 2.1 is not installed. Run: pip install -e ".[sam]"'
                )
            import torch  # type: ignore[import-not-found, unused-ignore]
            from sam2.sam2_video_predictor import (  # type: ignore[import-not-found, import-untyped, unused-ignore]
                SAM2VideoPredictor,
            )

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._predictor = SAM2VideoPredictor.from_pretrained(
                SAM_MODELS[self.model],
                device=device,
            )
            # Hole filling needs SAM 2's optional compiled extension; _merge() does it instead.
            self._predictor.fill_hole_area = 0
        return self._predictor

    def _inference(self) -> AbstractContextManager[Any]:
        predictor = self._load()
        import torch  # type: ignore[import-not-found, unused-ignore]

        if predictor.device.type == "cuda":
            return torch.autocast("cuda", dtype=torch.bfloat16)
        return nullcontext()

    def _state(self, frames: Sequence[np.ndarray]) -> _SamState:
        return _SamState(self._load(), frames)

    def _first_overlays(
        self,
        state: Any,
        frame: np.ndarray,
        frame_index: int,
        regions: Sequence[Region],
        key_mask: np.ndarray | None,
        own_mask: np.ndarray | None,
        lasting: Sequence[np.ndarray | None],
    ) -> list[_OverlayTrack]:
        """Prompt SAM 2.1 on the keyframe with the boxes, or with a mask drawn by hand."""
        if own_mask is None or key_mask is None:
            shapes = self._prompt_boxes(state, frame_index, regions)
        else:
            shapes = split_by_region(own_mask, regions)
        if key_mask is None:
            return [
                _OverlayTrack(frame, shape, lasting=stays)
                for shape, stays in zip(shapes, lasting, strict=True)
            ]
        overlays = []
        for shape, drawn in zip(shapes, split_by_region(key_mask, regions), strict=True):
            if drawn.any():
                overlays.append(_OverlayTrack(frame, drawn, own=shape))
        self._load().reset_state(state)
        self._prompt_masks(state, frame_index, [overlay.mask for overlay in overlays])
        return overlays

    def _prompt_boxes(
        self,
        state: Any,
        frame_index: int,
        regions: Sequence[Region],
    ) -> list[np.ndarray]:
        if not regions:
            raise ValueError("SAM 2.1 needs at least one watermark region")
        logits: Any = None
        for object_id, region in enumerate(regions):
            box = [region.x, region.y, region.x + region.width, region.y + region.height]
            _, _, logits = self._load().add_new_points_or_box(
                state,
                frame_idx=frame_index,
                obj_id=object_id,
                box=np.asarray(box, dtype=np.float32),
            )
        masks = _to_masks(logits)
        # An empty result means SAM saw nothing in the box, so trust the user's rectangle.
        return [
            mask if mask.any() else _region_as_mask(region, mask.shape)
            for mask, region in zip(masks, regions, strict=True)
        ]

    def _prompt_masks(self, state: Any, frame_index: int, masks: Sequence[np.ndarray]) -> None:
        for object_id, mask in enumerate(masks):
            self._load().add_new_mask(state, frame_index, object_id, mask)

    def _propagate(
        self,
        state: Any,
        prompt_index: int,
        reverse: bool,
    ) -> Iterator[tuple[int, list[np.ndarray]]]:
        for index, _, logits in self._load().propagate_in_video(
            state,
            start_frame_idx=prompt_index,
            reverse=reverse,
        ):
            yield index, _to_masks(logits)


class _SamState:
    """Materialize frames as the JPEG folder SAM 2 expects and clean up afterwards."""

    def __init__(self, predictor: Any, frames: Sequence[np.ndarray]) -> None:
        self._predictor = predictor
        self._frames = frames
        self._temp = tempfile.TemporaryDirectory(prefix="alpha_wm_sam_")

    def __enter__(self) -> Any:
        for index, frame in enumerate(self._frames):
            path = Path(self._temp.name) / f"{index:05d}.jpg"
            cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 97])
        return self._predictor.init_state(
            self._temp.name,
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
        )

    def __exit__(self, *_: object) -> None:
        self._temp.cleanup()


def _to_masks(logits: Any) -> list[np.ndarray]:
    return [mask[0] for mask in (logits > 0.0).cpu().numpy()]


def _union(masks: Sequence[np.ndarray], shape: tuple[int, ...]) -> np.ndarray:
    union: np.ndarray = np.zeros(shape, dtype=bool)
    for mask in masks:
        union |= mask
    return union


def _merge(masks: Sequence[np.ndarray]) -> np.ndarray:
    """Union all objects and close pinholes inside them."""
    union = np.logical_or.reduce(masks).astype(np.uint8) * 255
    kernel: np.ndarray = np.ones((5, 5), np.uint8)
    return cv2.morphologyEx(union, cv2.MORPH_CLOSE, kernel)


def _region_as_mask(region: Region, shape: tuple[int, ...]) -> np.ndarray:
    mask: np.ndarray = np.zeros(shape, dtype=bool)
    mask[region.y : region.y + region.height, region.x : region.x + region.width] = True
    return mask


def _read_frame(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path))
    if frame is None:
        raise RuntimeError(f"Could not read frame: {path}")
    return frame


def _write_mask(path: Path, mask: np.ndarray) -> None:
    if not cv2.imwrite(str(path), mask):
        raise RuntimeError(f"Could not write mask: {path}")
