"""Parts of a video given as times, for example ``0:05-0:12, 1:30-``."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence

from .scenes import Scene

# Start and end in seconds. An open end is infinite and means the end of the video.
TimeRange = tuple[float, float]

# ProPainter compares neighbouring frames, so it cannot work on a single one.
MIN_PART_FRAMES = 2

_CLOCK = r"(?:(?:\d+:)?\d+:)?\d+(?:\.\d+)?"
_PART = re.compile(rf"\s*({_CLOCK})\s*[-–]\s*({_CLOCK})?\s*")


def parse_time_ranges(text: str) -> tuple[TimeRange, ...]:
    """Read parts separated by commas; times are seconds, M:SS or H:MM:SS."""
    ranges: list[TimeRange] = []
    for part in re.split(r"[,;\n]", text):
        if not part.strip():
            continue
        match = _PART.fullmatch(part)
        if match is None:
            raise ValueError(f'"{part.strip()}" is not a part of a video. Write it like 0:05-0:12')
        end = _seconds(match[2]) if match[2] else math.inf
        ranges.append((_seconds(match[1]), end))
    validate_time_ranges(ranges)
    return tuple(ranges)


def validate_time_ranges(ranges: Sequence[TimeRange]) -> None:
    for start, end in ranges:
        if not 0 <= start < end:
            raise ValueError(f'the part "{format_time_range((start, end))}" must end after it starts')


def format_time_range(value: TimeRange) -> str:
    """Write one part so that parse_time_ranges() reads the same times again."""
    start, end = value
    return f"{format_time(start)}-{'' if math.isinf(end) else format_time(end)}"


def format_time(seconds: float) -> str:
    """Return M:SS or H:MM:SS, with milliseconds only where they matter."""
    total = round(seconds * 1000)
    minutes, rest = divmod(total, 60_000)
    hours, minutes = divmod(minutes, 60)
    clock = f"{hours}:{minutes:02d}" if hours else str(minutes)
    fraction = f".{rest % 1000:03d}".rstrip("0") if rest % 1000 else ""
    return f"{clock}:{rest // 1000:02d}{fraction}"


def frames_in_ranges(
    ranges: Sequence[TimeRange], fps: float, frame_count: int, first_frame: int = 0
) -> list[Scene]:
    """Return the covered frames as sorted, separate parts; without ranges, the whole video.

    ``first_frame`` is the frame of the source video that counts as frame 0 here.
    """
    if not ranges:
        return [Scene(0, frame_count)]
    parts: list[Scene] = []
    for start, end in sorted(ranges):
        # The tolerance keeps 0:05 at frame 125 when 5 * fps is 125.0000001.
        low = max(0, math.floor(start * fps + 1e-3) - first_frame)
        high = frame_count
        if not math.isinf(end):
            high = min(high, math.ceil(end * fps - 1e-3) - first_frame)
        if low >= high:
            continue
        if high - low < MIN_PART_FRAMES:
            high = min(frame_count, low + MIN_PART_FRAMES)
            low = max(0, high - MIN_PART_FRAMES)
        if parts and low <= parts[-1].end:
            parts[-1] = Scene(parts[-1].start, max(parts[-1].end, high))
        else:
            parts.append(Scene(low, high))
    return parts


def _seconds(clock: str) -> float:
    fields = [float(field) for field in clock.split(":")]
    if any(field >= 60 for field in fields[1:]):
        raise ValueError(f'"{clock}" is not a time: minutes and seconds go up to 59')
    total = 0.0
    for field in fields:
        total = total * 60 + field
    return total
