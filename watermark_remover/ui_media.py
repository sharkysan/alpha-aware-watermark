"""Frame access and preview images for the Gradio UI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .models import Region
from .video import probe_video

THUMBNAIL_COUNT = 5
THUMBNAIL_WIDTH = 192
# The mask in the editor is see-through, so the picture stays visible while painting.
PAINT_COLOR = (47, 139, 255)
PAINT_OPACITY = 0.6
# Small areas are enlarged to this width, so a brush can follow thin strokes.
EDITOR_WIDTH = 960


@dataclass(frozen=True)
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    size_bytes: int

    @property
    def duration_seconds(self) -> float:
        return self.frame_count / self.fps if self.fps > 0 else 0.0


@dataclass(frozen=True, eq=False)
class MaskPreview:
    """A confirmed mask and what it was made from.

    Compared by identity, because Gradio hashes its states and images have no hash.
    """

    frame: np.ndarray
    mask: np.ndarray
    keyframe: int
    regions: tuple[Region, ...]
    # The mask as an image file, once it was corrected by hand before the check.
    file: str | None = None
    corrected: bool = False
    # Whether this is a frame of the checked video instead of the confirmed keyframe.
    reviewed: bool = False


def read_video_info(path: str | Path) -> VideoInfo:
    source = Path(path)
    width, height, fps, frame_count = probe_video(source)
    if width <= 0 or height <= 0:
        raise RuntimeError(f"Could not read a video stream from {source.name}")
    return VideoInfo(
        path=str(source),
        width=width,
        height=height,
        fps=fps,
        frame_count=max(1, frame_count),
        size_bytes=source.stat().st_size,
    )


def read_frame_rgb(path: str | Path, index: int) -> np.ndarray:
    """Read one frame as RGB, stepping back when a container overstates its length."""
    capture = cv2.VideoCapture(str(path))
    try:
        for candidate in (index, index - 1, index - 5, 0):
            if candidate < 0:
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, candidate)
            ok, frame = capture.read()
            if ok and frame is not None:
                return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
    raise RuntimeError(f"Could not read frame {index} from {Path(path).name}")


def thumbnail_indices(keyframe: int, frame_count: int, count: int = THUMBNAIL_COUNT) -> list[int]:
    """Return evenly spaced frames around the keyframe, always including it."""
    step = max(1, min(10, (frame_count - 1) // max(1, count - 1)))
    available = min(count, frame_count)
    before = min(available // 2, keyframe // step)
    after = min(available - 1 - before, (frame_count - 1 - keyframe) // step)
    before = min(available - 1 - after, keyframe // step)
    return [keyframe + offset * step for offset in range(-before, after + 1)]


def read_thumbnails(info: VideoInfo, keyframe: int) -> tuple[list[tuple[np.ndarray, str]], int]:
    """Return captioned thumbnails and the position of the keyframe among them."""
    indices = thumbnail_indices(keyframe, info.frame_count)
    height = max(1, round(info.height * THUMBNAIL_WIDTH / info.width))
    items = [
        (
            cv2.resize(
                read_frame_rgb(info.path, index),
                (THUMBNAIL_WIDTH, height),
                interpolation=cv2.INTER_AREA,
            ),
            str(index),
        )
        for index in indices
    ]
    return items, indices.index(keyframe)


def blend_mask_preview(frame: np.ndarray, mask: np.ndarray, opacity: float) -> np.ndarray:
    """Show the black-and-white mask over the frame; 100 percent hides the frame."""
    share = min(1.0, max(0.0, opacity / 100.0))
    mask_rgb = np.repeat(mask[..., None], 3, axis=2).astype(np.float32)
    blended = frame.astype(np.float32) * (1.0 - share) + mask_rgb * share
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def painting_area(preview: MaskPreview) -> Region:
    """Return the mask and the boxes with their surroundings, which is what the editor shows.

    In the checked video the mask can be at a wrong place, so there it is the whole picture.
    """
    height, width = preview.mask.shape
    if preview.reviewed:
        return Region(0, 0, width, height)
    x, y, mask_width, mask_height = cv2.boundingRect(preview.mask)
    places = [*preview.regions, Region(x, y, mask_width, mask_height)]
    left = min(place.x for place in places)
    top = min(place.y for place in places)
    right = max(place.x + place.width for place in places)
    bottom = max(place.y + place.height for place in places)
    margin = max(24, (right - left) // 4, (bottom - top) // 2)
    left, top = max(0, left - margin), max(0, top - margin)
    return Region(
        x=left,
        y=top,
        width=min(width, right + margin) - left,
        height=min(height, bottom + margin) - top,
    )


def editor_value(preview: MaskPreview) -> dict[str, Any]:
    """Return the enlarged picture and the mask as a layer to paint on and erase from."""
    area = painting_area(preview)
    rows, columns = slice(area.y, area.y + area.height), slice(area.x, area.x + area.width)
    size = _editor_size(area)
    picture = cv2.resize(preview.frame[rows, columns], size, interpolation=cv2.INTER_CUBIC)
    mask = cv2.resize(preview.mask[rows, columns], size, interpolation=cv2.INTER_NEAREST)
    layer: np.ndarray = np.zeros((*mask.shape, 4), np.uint8)
    layer[mask > 0] = (*PAINT_COLOR, round(255 * PAINT_OPACITY))
    return {"background": picture, "layers": [layer], "composite": None}


def corrected_mask(preview: MaskPreview, drawing: dict[str, Any] | None) -> np.ndarray:
    """Return the mask of the whole frame after painting and erasing in the editor."""
    area = painting_area(preview)
    painted: np.ndarray = np.zeros((area.height, area.width), np.uint8)
    for layer in (drawing or {}).get("layers") or []:
        opacity = cv2.resize(
            layer[..., 3], (area.width, area.height), interpolation=cv2.INTER_AREA
        )
        painted = np.maximum(painted, opacity)
    mask = preview.mask.copy()
    # Half of the paint's opacity ignores the soft edge of the brush.
    mask[area.y : area.y + area.height, area.x : area.x + area.width] = np.where(
        painted >= 255 * PAINT_OPACITY / 2, 255, 0
    )
    return mask


def _editor_size(area: Region) -> tuple[int, int]:
    factor = max(1.0, EDITOR_WIDTH / area.width)
    return round(area.width * factor), round(area.height * factor)
