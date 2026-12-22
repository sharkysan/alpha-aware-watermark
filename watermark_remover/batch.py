"""Process every video in a folder with one set of regions and settings."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from .cancellation import CancelToken, PipelineCancelled
from .models import PipelineConfig, Region
from .video import probe_video

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
RESULT_SUFFIX = "_alpha_clean"

RunOne = Callable[[PipelineConfig], Path]


@dataclass(frozen=True)
class BatchItem:
    """State of one video: waiting, running, done, failed or stopped."""

    source: Path
    state: str = "waiting"
    seconds: float = 0.0
    message: str = ""


def find_videos(folder: Path) -> list[Path]:
    """Return the videos in a folder by name, without results of earlier runs."""
    if not folder.is_dir():
        raise ValueError(f"This folder does not exist: {folder}")
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file()
        and path.suffix.lower() in VIDEO_SUFFIXES
        and path.stem.strip(".")
        and not path.stem.endswith(RESULT_SUFFIX)
    )


def result_names(videos: Sequence[Path]) -> dict[Path, str]:
    """Return a result name for every video; equal names keep their file type in it."""
    counts = Counter(video.stem.lower() for video in videos)
    return {
        video: video.stem
        if counts[video.stem.lower()] == 1
        else f"{video.stem}_{video.suffix[1:].lower()}"
        for video in videos
    }


def scale_regions(
    regions: Sequence[Region], source: tuple[int, int], target: tuple[int, int]
) -> tuple[Region, ...]:
    """Carry boxes over to a video with another resolution but the same shape."""
    if source == target:
        return tuple(regions)
    if abs(source[0] / source[1] - target[0] / target[1]) > 0.01:
        raise ValueError(
            f"The picture has another shape ({target[0]}×{target[1]}) than the video "
            f"the box was drawn on ({source[0]}×{source[1]})"
        )
    factor = target[0] / source[0]
    return tuple(
        Region(
            x=round(region.x * factor),
            y=round(region.y * factor),
            width=max(1, round(region.width * factor)),
            height=max(1, round(region.height * factor)),
        ).clamp(*target)
        for region in regions
    )


def config_for(
    video: Path,
    output_dir: Path,
    template: PipelineConfig,
    drawn_on: tuple[int, int] | None,
    name: str,
) -> PipelineConfig:
    """Apply the template's settings to one video."""
    width, height, _, frame_count = probe_video(video)
    regions = template.selected_regions
    if drawn_on is not None:
        regions = scale_regions(regions, drawn_on, (width, height))
    return replace(
        template,
        input_path=video,
        output_path=output_dir / f"{name}{RESULT_SUFFIX}.mp4",
        report_path=output_dir / f"{name}_alpha_quality.csv",
        region=None,
        regions=regions,
        keyframe=min(template.keyframe, max(0, frame_count - 1)),
        checkpoint_dir=template.checkpoint_dir,
    )


def run_batch(
    videos: Sequence[Path],
    output_dir: Path,
    template: PipelineConfig,
    run_one: RunOne,
    *,
    drawn_on: tuple[int, int] | None = None,
    cancel: CancelToken | None = None,
) -> Iterator[list[BatchItem]]:
    """Process the videos one after another and yield the state of all after each change.

    Videos with a finished result are skipped, so a stopped batch can be started again.
    """
    token = cancel or CancelToken()
    items = [BatchItem(video) for video in videos]
    names = result_names(videos)
    output_dir.mkdir(parents=True, exist_ok=True)
    for index, video in enumerate(videos):
        if token.cancelled:
            items[index:] = [replace(item, state="stopped") for item in items[index:]]
            yield list(items)
            return
        started = time.monotonic()
        items[index] = replace(items[index], state="running")
        yield list(items)
        try:
            config = config_for(video, output_dir, template, drawn_on, names[video])
            if config.output_path.exists():
                items[index] = BatchItem(video, "done", 0.0, "Result already exists")
                yield list(items)
                continue
            result = run_one(config)
            items[index] = BatchItem(video, "done", time.monotonic() - started, result.name)
        except PipelineCancelled:
            token.cancel()
            items[index] = BatchItem(video, "stopped", time.monotonic() - started)
        except (RuntimeError, ValueError, OSError) as exc:
            message = (str(exc).strip() or type(exc).__name__).splitlines()[0]
            items[index] = BatchItem(video, "failed", time.monotonic() - started, message)
        yield list(items)
