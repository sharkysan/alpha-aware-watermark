from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .models import Region

# ProPainter's RAFT stage needs roughly this many pixels per side after resizing.
MIN_PROCESSED_SIDE = 160
# ProPainter grows its mask by a few pixels, so its result is valid slightly past ours.
BLEND_GROW = 4
BLEND_SIGMA = 1.5


@dataclass(frozen=True)
class InpaintedPatch:
    """ProPainter frames for one ROI, starting at one absolute frame index."""

    start: int
    roi: Region
    frames: Sequence[Path]


def find_mask_rois(
    mask_paths: Sequence[Path],
    frame_width: int,
    frame_height: int,
    padding: int,
    min_side: int = 0,
) -> list[Region]:
    """Return separate padded ROIs, so distant watermarks do not share one huge crop."""
    union = _mask_union(mask_paths, frame_width, frame_height)
    count, _, stats, _ = cv2.connectedComponentsWithStats(union, connectivity=8)
    rois = [
        _pad(
            Region(
                x=int(stats[label, cv2.CC_STAT_LEFT]),
                y=int(stats[label, cv2.CC_STAT_TOP]),
                width=int(stats[label, cv2.CC_STAT_WIDTH]),
                height=int(stats[label, cv2.CC_STAT_HEIGHT]),
            ),
            padding,
            min_side,
            frame_width,
            frame_height,
        )
        for label in range(1, count)
    ]
    return _merge_overlapping(rois)


def min_roi_side(resize_ratio: float) -> int:
    """Return the smallest ROI side that survives ProPainter's own downscaling."""
    return math.ceil(MIN_PROCESSED_SIDE / min(1.0, resize_ratio))


def crop_sequence(
    frame_paths: Sequence[Path],
    mask_paths: Sequence[Path],
    roi: Region,
    output_frames_dir: Path,
    output_masks_dir: Path,
) -> bool:
    """Crop frames and masks to an ROI; return False when every mask crop is empty."""
    output_frames_dir.mkdir(parents=True, exist_ok=True)
    output_masks_dir.mkdir(parents=True, exist_ok=True)
    rows = slice(roi.y, roi.y + roi.height)
    columns = slice(roi.x, roi.x + roi.width)
    has_pixels = False
    for index, (frame_path, mask_path) in enumerate(zip(frame_paths, mask_paths, strict=True)):
        mask = _read(mask_path, cv2.IMREAD_GRAYSCALE)[rows, columns]
        has_pixels = has_pixels or bool(mask.any())
        name = f"{index:05d}.png"
        _write(output_frames_dir / name, _read(frame_path)[rows, columns])
        _write(output_masks_dir / name, mask)
    return has_pixels


def composite_patches(
    frame_paths: Sequence[Path],
    mask_paths: Sequence[Path],
    patches: Sequence[InpaintedPatch],
    output_dir: Path,
) -> None:
    """Blend inpainted patches into the frames, touching only masked pixels."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, (frame_path, mask_path) in enumerate(zip(frame_paths, mask_paths, strict=True)):
        frame = _read(frame_path, cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)
        active = [p for p in patches if p.start <= index < p.start + len(p.frames)]
        if active:
            mask = _read(mask_path, cv2.IMREAD_GRAYSCALE)
            for patch in active:
                blend_patch(frame, _read(patch.frames[index - patch.start]), mask, patch.roi)
        _write(output_dir / f"{index:06d}.png", frame)


def blend_patch(frame: np.ndarray, patch: np.ndarray, mask: np.ndarray, roi: Region) -> None:
    """Blend one inpainted ROI into frame in place, with a short feather around the mask.

    The frame can have 16 bits per channel; the patch always has 8.
    """
    if patch.shape[:2] != (roi.height, roi.width):
        patch = cv2.resize(patch, (roi.width, roi.height), interpolation=cv2.INTER_CUBIC)
    rows = slice(roi.y, roi.y + roi.height)
    columns = slice(roi.x, roi.x + roi.width)
    inside = (mask[rows, columns] > 0).astype(np.float32)
    kernel: np.ndarray = np.ones((2 * BLEND_GROW + 1,) * 2, np.uint8)
    feathered = cv2.GaussianBlur(cv2.dilate(inside, kernel), (0, 0), BLEND_SIGMA)
    weight = np.maximum(feathered, inside)[..., None]
    original: np.ndarray = frame[rows, columns].astype(np.float32)
    limit = np.iinfo(frame.dtype).max
    blended = original * (1.0 - weight) + patch.astype(np.float32) * (limit / 255 * weight)
    frame[rows, columns] = np.clip(np.rint(blended), 0, limit).astype(frame.dtype)


def _mask_union(mask_paths: Sequence[Path], frame_width: int, frame_height: int) -> np.ndarray:
    union: np.ndarray = np.zeros((frame_height, frame_width), np.uint8)
    for mask_path in mask_paths:
        union = np.maximum(union, _read(mask_path, cv2.IMREAD_GRAYSCALE))
    return union


def _pad(
    region: Region,
    padding: int,
    min_side: int,
    frame_width: int,
    frame_height: int,
) -> Region:
    left, right = _pad_axis(region.x, region.width, padding, min_side, frame_width)
    top, bottom = _pad_axis(region.y, region.height, padding, min_side, frame_height)
    return Region(left, top, right - left, bottom - top)


def _pad_axis(start: int, length: int, padding: int, min_side: int, limit: int) -> tuple[int, int]:
    low = max(0, start - padding)
    high = min(limit, start + length + padding)
    missing = min(min_side, limit) - (high - low)
    if missing > 0:
        low = max(0, low - missing // 2)
        high = min(limit, low + min(min_side, limit))
        low = max(0, high - min(min_side, limit))
    return low, high


def _merge_overlapping(rois: list[Region]) -> list[Region]:
    merged: list[Region] = []
    pending = list(rois)
    while pending:
        current = pending.pop()
        overlapping = [other for other in merged if _overlaps(current, other)]
        if not overlapping:
            merged.append(current)
            continue
        for other in overlapping:
            merged.remove(other)
            current = _bounding(current, other)
        pending.append(current)
    return sorted(merged, key=lambda roi: (roi.y, roi.x))


def _overlaps(a: Region, b: Region) -> bool:
    return (
        a.x < b.x + b.width
        and b.x < a.x + a.width
        and a.y < b.y + b.height
        and b.y < a.y + a.height
    )


def _bounding(a: Region, b: Region) -> Region:
    left, top = min(a.x, b.x), min(a.y, b.y)
    right = max(a.x + a.width, b.x + b.width)
    bottom = max(a.y + a.height, b.y + b.height)
    return Region(left, top, right - left, bottom - top)


def _read(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    return image


def _write(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise RuntimeError(f"Could not write image: {path}")
