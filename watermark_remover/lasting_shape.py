"""Find the strokes inside a box that stay in place while the picture behind them moves.

SAM 2.1 sees one frame at a time and often misses letters of thin, translucent text. Over
the whole video, the text is the only thing that stays, so its strokes can be told apart.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import cv2
import numpy as np

from .models import Region
from .overlay_finder import edge_gradients, lasting_edges

MIN_FRAMES = 8
SAMPLES = 60
# Pixels around the box that show whether the picture itself moves.
SURROUNDINGS = 16
# Share of lasting edges around the box, compared to inside, that means a still picture.
MAX_STILL = 0.3
# Share of the box that lasting edges must cover, so chance finds do not count.
MIN_SHARE = 0.02
# Share of its usual gradient with which a stroke counts as visible in a frame.
VISIBLE = 0.3
# A frame shows the overlay when at least half of the strokes are visible. In these frames,
# nearly every stroke must be there. Changing subtitles only have parts in common.
SHOWN = 0.5
STEADY = 0.8
# Share of the shape a mask must cover to show the same overlay.
SAME_PLACE = 0.2


def find_lasting_shapes(
    frames: Iterable[np.ndarray], regions: Sequence[Region]
) -> list[np.ndarray | None]:
    """Return the lasting shape in every box as a full-size mask, or None without one."""
    crops: list[list[np.ndarray]] = [[] for _ in regions]
    size = (0, 0)
    for frame in frames:
        size = frame.shape[:2]
        for pieces, region in zip(crops, regions, strict=True):
            pieces.append(frame[_window(region, size)].copy())
    return [
        _shape_in(pieces, region, size) for pieces, region in zip(crops, regions, strict=True)
    ]


def complete(mask: np.ndarray, shape: np.ndarray | None) -> np.ndarray:
    """Add the lasting shape to a mask that shows the same overlay at the same place."""
    if shape is None or (mask & shape).sum() < SAME_PLACE * shape.sum():
        return mask
    return mask | shape


def _window(region: Region, size: tuple[int, int]) -> tuple[slice, slice]:
    return (
        slice(max(0, region.y - SURROUNDINGS), min(size[0], region.y + region.height + SURROUNDINGS)),
        slice(max(0, region.x - SURROUNDINGS), min(size[1], region.x + region.width + SURROUNDINGS)),
    )


def _shape_in(
    crops: Sequence[np.ndarray], region: Region, size: tuple[int, int]
) -> np.ndarray | None:
    if len(crops) < MIN_FRAMES:
        return None
    gradients = edge_gradients(crops)
    edges, middle = lasting_edges(gradients)
    rows, columns = _window(region, size)
    inside: np.ndarray = np.zeros(edges.shape, dtype=bool)
    top, left = region.y - rows.start, region.x - columns.start
    inside[top : top + region.height, left : left + region.width] = True
    share = float(edges[inside].mean())
    around = float(edges[~inside].mean()) if not inside.all() else 0.0
    if share < MIN_SHARE or around > MAX_STILL * share:
        return None
    if not _is_one_overlay(gradients, middle, edges & inside):
        return None
    # Edges run along both sides of a stroke. Closing fills the stroke between them.
    strokes = cv2.morphologyEx(
        (edges & inside).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
    )
    shape: np.ndarray = np.zeros(size, dtype=bool)
    shape[rows, columns] = cv2.dilate(strokes, np.ones((3, 3), np.uint8)) > 0
    return shape


def _is_one_overlay(gradients: np.ndarray, middle: np.ndarray, edges: np.ndarray) -> bool:
    """Tell whether the strokes appear together, and not as parts of changing text."""
    usual = middle[edges]
    visible = (gradients[:, edges] * usual).sum(axis=2) > VISIBLE * (usual**2).sum(axis=1)
    shown = visible.mean(axis=1) > SHOWN
    if int(shown.sum()) < MIN_FRAMES:
        return False
    return bool((visible[shown].mean(axis=0) >= STEADY).mean() >= STEADY)
