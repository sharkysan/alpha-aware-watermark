from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from .models import Region


def region_mask(
    frame_width: int,
    frame_height: int,
    region: Region,
    feather_sigma: float = 1.0,
) -> np.ndarray:
    region = region.clamp(frame_width, frame_height)
    mask: np.ndarray = np.zeros((frame_height, frame_width), np.uint8)
    x2 = region.x + region.width
    y2 = region.y + region.height
    mask[region.y:y2, region.x:x2] = 255

    if feather_sigma > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), feather_sigma)

    return mask


def load_frame_mask(
    mask_dir: Path,
    frame_index: int,
    frame_width: int,
    frame_height: int,
) -> np.ndarray | None:
    candidates = [
        mask_dir / f"{frame_index:06d}.png",
        mask_dir / f"{frame_index:05d}.png",
        mask_dir / f"{frame_index:06d}.jpg",
        mask_dir / f"{frame_index:05d}.jpg",
    ]
    for path in candidates:
        if not path.exists():
            continue
        mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue
        if mask.shape != (frame_height, frame_width):
            mask = cv2.resize(
                mask,
                (frame_width, frame_height),
                interpolation=cv2.INTER_NEAREST,
            )
        return mask

    return None


def load_key_mask(path: Path, frame_width: int, frame_height: int) -> np.ndarray:
    """Read a mask drawn for the keyframe and fit it to the video's resolution."""
    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Could not read the keyframe mask: {path}")
    height, width = mask.shape
    if abs(width / height - frame_width / frame_height) > 0.01:
        raise ValueError(
            f"The keyframe mask has another shape ({width}×{height}) than the video "
            f"({frame_width}×{frame_height})"
        )
    if (width, height) != (frame_width, frame_height):
        mask = cv2.resize(mask, (frame_width, frame_height), interpolation=cv2.INTER_NEAREST)
    # Half grey as the limit ignores the noise around edges in a JPEG.
    binary: np.ndarray = np.where(mask >= 128, 255, 0).astype(np.uint8)
    if not binary.any():
        raise ValueError("The keyframe mask is empty: paint the watermark white")
    return binary


def split_by_region(mask: np.ndarray, regions: Sequence[Region]) -> list[np.ndarray]:
    """Give every connected piece of a mask to the box it belongs to.

    A piece belongs to the box that covers most of it, or else to the nearest one.
    The result has one mask for every box, which can be empty.
    """
    if len(regions) < 2:
        return [mask > 0]
    count, labels, _, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    owners: np.ndarray = np.full(count, -1)
    for label in range(1, count):
        piece = labels == label
        covered = [
            int(piece[box.y : box.y + box.height, box.x : box.x + box.width].sum())
            for box in regions
        ]
        x, y = centers[label]
        distances = [
            float(np.hypot(box.x + box.width / 2 - x, box.y + box.height / 2 - y))
            for box in regions
        ]
        owners[label] = np.argmax(covered) if any(covered) else np.argmin(distances)
    return [owners[labels] == number for number in range(len(regions))]
