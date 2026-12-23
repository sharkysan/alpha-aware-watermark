"""Find static overlays without a model: their edges stay while the picture moves."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import cv2
import numpy as np

from .models import Region

SAMPLES = 60
WORK_WIDTH = 960
# Lasting edge strength in grey levels per pixel.
MIN_EDGE = 3.0
# How far the lasting edge must stand out from what a moving picture gives by chance.
MIN_CERTAINTY = 8.0
# Overlays are small; larger areas are borders or a still picture.
MAX_AREA = 0.12
MIN_AREA = 0.0004
MAX_RESULTS = 3


def sample_video(path: Path, count: int = SAMPLES) -> list[np.ndarray]:
    """Read frames spread over the whole video."""
    return [frame for _, frame in sample_frames(path, count)]


def sample_frames(path: Path, count: int) -> list[tuple[int, np.ndarray]]:
    """Read frames spread over the whole video, together with their numbers."""
    return list(iter_frames(path, count))


def iter_frames(path: Path, count: int) -> Iterator[tuple[int, np.ndarray]]:
    """Read the same frames as ``sample_frames`` one by one, which needs less memory."""
    capture = cv2.VideoCapture(str(path))
    try:
        total = max(1, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        wanted = {int(i) for i in np.linspace(0, total - 1, min(count, total))}
        if total <= 40 * count:
            # Reading on is faster than seeking when the samples lie close together.
            for index in range(total):
                if not capture.grab():
                    break
                if index in wanted:
                    ok, frame = capture.retrieve()
                    if ok and frame is not None:
                        yield index, frame
            return
        for index in sorted(wanted):
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if ok and frame is not None:
                yield index, frame
    finally:
        capture.release()


def find_static_overlays(frames: Sequence[np.ndarray]) -> list[Region]:
    """Return boxes around overlays that stay in place, the most distinct one first."""
    if len(frames) < 5:
        return []
    height, width = frames[0].shape[:2]
    scale = min(1.0, WORK_WIDTH / width)
    size = (round(width * scale), round(height * scale))
    edges, middle = lasting_edges(
        edge_gradients([cv2.resize(frame, size, interpolation=cv2.INTER_AREA) for frame in frames])
    )
    if edges.mean() > 0.15:
        return []  # The camera stands still, so everything lasts.

    reach = max(3, round(size[0] * 0.018))
    joined = cv2.morphologyEx(
        edges.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((reach, reach * 2), np.uint8)
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined, connectivity=8)
    found: list[tuple[float, Region]] = []
    for label in range(1, count):
        x, y, w, h, _ = (int(value) for value in stats[label])
        share = w * h / (size[0] * size[1])
        strength = float((np.linalg.norm(middle, axis=2) * edges)[labels == label].sum())
        if not MIN_AREA <= share <= MAX_AREA or min(w, h) < 6:
            continue
        if x <= 1 or y <= 1 or x + w >= size[0] - 1 or y + h >= size[1] - 1:
            continue  # Black bars and picture borders touch the edge.
        margin = 4
        found.append(
            (
                strength,
                Region(
                    x=round((x - margin) / scale),
                    y=round((y - margin) / scale),
                    width=round((w + 2 * margin) / scale),
                    height=round((h + 2 * margin) / scale),
                ).clamp(width, height),
            )
        )
    found.sort(key=lambda item: item[0], reverse=True)
    strongest = found[0][0] if found else 0.0
    return [region for strength, region in found[:MAX_RESULTS] if strength > 0.25 * strongest]


def edge_gradients(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Return how brightness changes across and down, with the shape (frames, height, width, 2)."""
    gradients = []
    for frame in frames:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
        across = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, scale=0.25)
        down = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, scale=0.25)
        gradients.append(np.stack([across, down], axis=2))
    return np.stack(gradients)


def lasting_edges(stack: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return where edges stay in place while the picture moves, and their usual gradient."""
    # Moving edges change sign and place, so their median vanishes. Overlay edges remain.
    middle = np.median(stack, axis=0)
    lasting = np.linalg.norm(middle, axis=2)
    spread = 1.4826 * np.median(np.abs(stack - middle), axis=0)
    chance = 1.2533 * np.linalg.norm(spread, axis=2) / np.sqrt(len(stack)) + 0.15
    edges: np.ndarray = (lasting > MIN_EDGE) & (lasting > MIN_CERTAINTY * chance)
    return edges, middle
