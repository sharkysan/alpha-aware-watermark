"""SAM 2.1 watermark segmentation with bidirectional, bounded-memory propagation."""

from __future__ import annotations

import gc
import importlib.util
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .cancellation import CancelToken
from .models import Region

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


def choose_mask(tracked: np.ndarray, last_good: np.ndarray, reference_area: int) -> np.ndarray:
    """Keep the previous mask when the tracker lost most of the watermark."""
    if int(tracked.sum()) < reference_area * MIN_AREA_RATIO:
        return last_good
    return tracked


class Sam21Segmenter:
    """Segment boxed watermarks on one keyframe and track them in both directions."""

    def __init__(self, model: str = DEFAULT_SAM_MODEL) -> None:
        if model not in SAM_MODELS:
            raise ValueError(f"sam_model must be one of: {', '.join(SAM_MODELS)}")
        self.model = model
        self._predictor: Any = None

    def segment(self, frame: np.ndarray, regions: Sequence[Region]) -> np.ndarray:
        """Return the uint8 mask SAM 2.1 finds for the boxes on a single frame."""
        with self._inference(), self._state([frame]) as state:
            masks = self._prompt_boxes(state, 0, regions)
        return _merge(masks)

    def track(
        self,
        frame_paths: Sequence[Path],
        keyframe: int,
        regions: Sequence[Region],
        output_dir: Path,
        *,
        on_progress: TrackProgress | None = None,
        cancel: CancelToken | None = None,
    ) -> int:
        """Write one mask per frame and return how many frames reused an older mask."""
        output_dir.mkdir(parents=True, exist_ok=True)
        token = cancel or CancelToken()
        reused: set[int] = set()
        done: set[int] = set()
        key_masks: list[np.ndarray] = []
        seeds: list[np.ndarray] = []

        with self._inference():
            for start, end, reverse in plan_windows(keyframe, len(frame_paths), WINDOW_FRAMES):
                token.raise_if_cancelled()
                frames = [_read_frame(path) for path in frame_paths[start:end]]
                prompt_index = (end - 1 if reverse else start) - start
                with self._state(frames) as state:
                    if not key_masks:
                        key_masks = self._prompt_boxes(state, prompt_index, regions)
                        seeds = key_masks
                    else:
                        if start + prompt_index == keyframe:
                            seeds = key_masks
                        self._prompt_masks(state, prompt_index, seeds)

                    for local, masks in self._propagate(state, prompt_index, reverse):
                        token.raise_if_cancelled()
                        index = start + local
                        kept = [
                            choose_mask(mask, last, int(key.sum()))
                            for mask, last, key in zip(masks, seeds, key_masks, strict=True)
                        ]
                        if any(k is last for k, last in zip(kept, seeds, strict=True)):
                            reused.add(index)
                        seeds = kept
                        _write_mask(output_dir / f"{index:06d}.png", _merge(kept))
                        done.add(index)
                        if on_progress is not None:
                            on_progress(len(done), len(frame_paths))
        return len(reused)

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
