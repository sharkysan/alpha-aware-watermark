"""Find burned-in subtitles: text that keeps its line but changes its words."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .models import Region
from .overlay_finder import sample_frames

MODEL = Path(__file__).parent / "assets" / "text-detection-ppocrv3.onnx"
MODEL_WIDTH = 736
SAMPLES = 48
# Text on one line of subtitles varies by less than this share of its height.
LINE_TOLERANCE = 0.2
# Subtitles share one centre, up to this share of the picture's width, ...
ALIGNMENT_TOLERANCE = 0.02
# ... which lies close to the middle of the picture. Logos sit in the corners.
OFF_CENTRE = 0.08
# Texts whose widths differ by this share of the picture's width are different texts. The
# model sometimes splits a logo in two, so a clear share of all pairs must differ.
OTHER_TEXT = 0.025
MIN_DIFFERENT_PAIRS = 0.25
MIN_ASPECT = 2.5
MIN_SAMPLES = 4

# The text boxes of one sampled frame, together with its frame number.
Detection = tuple[int, Sequence[Region]]


@dataclass(frozen=True)
class SubtitleArea:
    """Box around all subtitles, and a frame that shows a wide one."""

    region: Region
    keyframe: int


def find_subtitles(
    video: Path, on_progress: Callable[[int, int], None] | None = None
) -> SubtitleArea | None:
    """Look for subtitles in frames spread over the whole video."""
    frames = sample_frames(video, SAMPLES)
    detections: list[Detection] = []
    for number, (index, frame) in enumerate(frames, start=1):
        detections.append((index, detect_text(frame)))
        if on_progress is not None:
            on_progress(number, len(frames))
    if not frames:
        return None
    height, width = frames[0][1].shape[:2]
    return choose_subtitle_area(detections, width, height)


def detect_text(frame: np.ndarray) -> list[Region]:
    """Return the box of every line of text in a frame."""
    height, width = frame.shape[:2]
    # The network needs sides that are multiples of 32.
    size = (MODEL_WIDTH, max(32, round(height * MODEL_WIDTH / width / 32) * 32))
    model = _model()
    model.setInputParams(1 / 255.0, size, (122.679, 116.669, 104.007))
    polygons, _ = model.detect(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    boxes = []
    for polygon in polygons:
        points = np.asarray(polygon, np.float64) * [width / size[0], height / size[1]]
        left, top = np.maximum(points.min(axis=0), 0)
        right, bottom = np.minimum(points.max(axis=0), [width, height])
        if right - left >= 4 and bottom - top >= 4:
            boxes.append(
                Region(round(left), round(top), round(right - left), round(bottom - top))
            )
    return boxes


def choose_subtitle_area(
    detections: Sequence[Detection], width: int, height: int
) -> SubtitleArea | None:
    """Tell subtitles from logos, which never change, and from text in the scene, which moves."""
    texts = [
        (index, box)
        for index, boxes in detections
        for box in boxes
        # Text in the scene is often cut off by the border; subtitles never are.
        if box.x > 2 and box.x + box.width < width - 2 and box.height < height * 0.15
    ]
    lines = [line for line in _lines(texts) if _is_subtitle_line(line, width)]
    if not lines:
        return None
    main = max(lines, key=len)
    chosen = list(main)
    row, size = _row(main)
    for line in _lines([text for text in texts if text not in main]):
        # A second line is rarer, so it only has to fit to the first one.
        other_row, other_size = _row(line)
        near = 0.5 * size < abs(other_row - row) < 2.2 * size
        if near and abs(other_size - size) < 0.4 * size and _aligned(line, width):
            chosen += line
    keyframe = max(main, key=lambda text: text[1].width)[0]
    margin = round(size * 0.25)
    left = min(box.x for _, box in chosen) - margin
    top = min(box.y for _, box in chosen) - margin
    right = max(box.x + box.width for _, box in chosen) + margin
    bottom = max(box.y + box.height for _, box in chosen) + margin
    left, top = max(0, left), max(0, top)
    return SubtitleArea(
        Region(left, top, min(right, width) - left, min(bottom, height) - top), keyframe
    )


def _lines(texts: Sequence[tuple[int, Region]]) -> list[list[tuple[int, Region]]]:
    """Group the texts of all samples that stand on the same line of the picture."""
    lines: list[list[tuple[int, Region]]] = []
    for text in sorted(texts, key=lambda item: item[1].y + item[1].height / 2):
        middle, size = text[1].y + text[1].height / 2, text[1].height
        for line in lines:
            row, usual = _row(line)
            same_size = 0.6 < size / usual < 1.7
            if same_size and abs(middle - row) <= LINE_TOLERANCE * usual:
                line.append(text)
                break
        else:
            lines.append([text])
    return lines


def _row(line: Sequence[tuple[int, Region]]) -> tuple[float, float]:
    """Return the middle and the height of a line."""
    middle = float(np.median([box.y + box.height / 2 for _, box in line]))
    return middle, float(np.median([box.height for _, box in line]))


def _is_subtitle_line(line: Sequence[tuple[int, Region]], width: int) -> bool:
    if len({index for index, _ in line}) < MIN_SAMPLES or not _aligned(line, width):
        return False
    widths = np.array([box.width for _, box in line], np.float64)
    heights = np.array([box.height for _, box in line], np.float64)
    different = np.abs(widths[:, None] - widths[None, :]) > OTHER_TEXT * width
    return bool(
        different.mean() >= MIN_DIFFERENT_PAIRS and np.median(widths / heights) >= MIN_ASPECT
    )


def _aligned(line: Sequence[tuple[int, Region]], width: int) -> bool:
    """Tell whether most texts share one centre in the middle of the picture."""
    centres = np.array([box.x + box.width / 2 for _, box in line])
    centre = float(np.median(centres))
    close = np.abs(centres - centre) <= ALIGNMENT_TOLERANCE * width
    return bool(close.mean() >= 0.75 and abs(centre - width / 2) <= OFF_CENTRE * width)


@cache
def _model() -> Any:
    model = cv2.dnn.TextDetectionModel_DB(cv2.dnn.readNet(str(MODEL)))
    model.setBinaryThreshold(0.3)
    model.setPolygonThreshold(0.5)
    model.setUnclipRatio(2.0)
    model.setMaxCandidates(200)
    return model
