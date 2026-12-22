"""Frame access and preview images for the Gradio UI."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .video import probe_video

THUMBNAIL_COUNT = 5
THUMBNAIL_WIDTH = 192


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
