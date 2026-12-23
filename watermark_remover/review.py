"""Track the mask through the video before the slow part, and correct it on any frame."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

from .cancellation import CancelToken
from .color import probe_color
from .disk import ensure_disk_space
from .masks import load_key_mask
from .models import PipelineConfig, Region
from .ports import CommandRunner
from .progress import PipelineProgress, ProgressReporter
from .sam21 import Sam21Segmenter
from .scenes import Scene
from .time_ranges import frames_in_ranges
from .video import extract_frames, probe_video

# A mask this much smaller or larger than usual deserves a look.
SMALL, LARGE = 0.4, 2.0
# Doubtful frames closer together than this count as one place.
SAME_PLACE = 5


class MaskReview:
    """The masks and frames of one video in a temporary folder.

    Every corrected frame is tracked in both directions up to the middle between it and the
    next corrected frame, so a correction never changes more than its own surroundings.
    """

    def __init__(self, config: PipelineConfig) -> None:
        self.config = config
        self._folder = tempfile.TemporaryDirectory(
            prefix="alpha_wm_review_", ignore_cleanup_errors=True
        )
        self.directory = Path(self._folder.name) / "masks"
        self._frames: list[Path] = []
        self._doubtful: set[int] = set()
        self._areas: dict[int, int] = {}
        self._own: dict[int, np.ndarray] = {}
        self.corrected: set[int] = set()
        self.span = Scene(0, 1)
        self.keyframe = config.keyframe

    def track(
        self,
        segmenter: Sam21Segmenter,
        runner: CommandRunner,
        report: ProgressReporter,
        cancel: CancelToken,
    ) -> None:
        """Track the confirmed mask through all frames that the run will need."""
        width, height, fps, frame_count = probe_video(self.config.input_path)
        # A good JPEG needs about a third of a byte per pixel.
        required = width * height * max(1, frame_count) // 3
        ensure_disk_space(Path(self._folder.name), required, label="mask check")
        report(PipelineProgress(0.02, "extracting", "Reading the video"))
        self._frames = extract_frames(
            self.config.input_path,
            Path(self._folder.name) / "frames",
            runner,
            color=probe_color(self.config.input_path, height),
            suffix=".jpg",
        )
        parts = frames_in_ranges(self.config.time_ranges, fps, len(self._frames))
        if not parts:
            raise ValueError("None of the chosen times is inside the video")
        self.keyframe = min(self.config.keyframe, len(self._frames) - 1)
        self.span = Scene(
            min(self.keyframe, parts[0].start), max(self.keyframe + 1, parts[-1].end)
        )
        drawn = None
        if self.config.key_mask is not None:
            drawn = load_key_mask(self.config.key_mask, width, height)
            self.corrected.add(self.keyframe)
        self._track(self.keyframe, self.span, drawn, None, segmenter, report, cancel)

    def correct(
        self,
        index: int,
        mask: np.ndarray,
        segmenter: Sam21Segmenter,
        report: ProgressReporter,
        cancel: CancelToken,
    ) -> None:
        """Use a mask drawn on one frame for that frame and its surroundings."""
        # SAM 2.1's own mask is on disk only until the first correction replaces it.
        if index not in self.corrected:
            self._own[index] = self.mask(index)
        own = self._own.get(index)
        others = sorted((self.corrected | {self.keyframe}) - {index})
        before = [other for other in others if other < index]
        after = [other for other in others if other > index]
        part = Scene(
            (before[-1] + index) // 2 + 1 if before else self.span.start,
            (index + after[0]) // 2 + 1 if after else self.span.end,
        )
        self._track(index, part, mask, own, segmenter, report, cancel)
        self.corrected.add(index)

    def covers(self, parts: Iterable[Scene]) -> bool:
        """Tell whether there is a mask for all these frames."""
        return all(self.span.start <= p.start and p.end <= self.span.end for p in parts)

    def mask(self, index: int) -> np.ndarray:
        return _read(self.directory / f"{index:06d}.png", cv2.IMREAD_GRAYSCALE)

    def frame_rgb(self, index: int) -> np.ndarray:
        return cv2.cvtColor(_read(self._frames[index], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def doubtful_places(self) -> list[int]:
        """Return the first frame of every place where the mask may be wrong."""
        usual = float(np.median(list(self._areas.values())))
        unusual = {
            index
            for index, area in self._areas.items()
            if not SMALL * usual <= area <= LARGE * usual
        }
        places: list[int] = []
        last = -SAME_PLACE
        for index in sorted((self._doubtful | unusual) - self.corrected):
            if index - last >= SAME_PLACE:
                places.append(index)
            last = index
        return places

    def close(self) -> None:
        self._folder.cleanup()

    def _track(
        self,
        prompt: int,
        part: Scene,
        drawn: np.ndarray | None,
        own: np.ndarray | None,
        segmenter: Sam21Segmenter,
        report: ProgressReporter,
        cancel: CancelToken,
    ) -> None:
        message = f"Tracking the mask from frame {prompt}"

        def on_progress(done: int, total: int) -> None:
            report(PipelineProgress(0.05 + 0.95 * done / total, "tracking", message))

        # The finished masks replace the old ones at the end, so Stop leaves them complete.
        fresh = Path(self._folder.name) / "new"
        shutil.rmtree(fresh, ignore_errors=True)
        summary = segmenter.track(
            self._frames[part.start : part.end],
            prompt - part.start,
            self._regions(drawn),
            fresh,
            key_mask=drawn,
            own_mask=own,
            on_progress=on_progress,
            cancel=cancel,
        )
        self.directory.mkdir(exist_ok=True)
        for path in fresh.glob("*.png"):
            index = int(path.stem) + part.start
            path.replace(self.directory / f"{index:06d}.png")
            self._areas[index] = cv2.countNonZero(self.mask(index))
        self._doubtful -= set(range(part.start, part.end))
        self._doubtful |= {index + part.start for index in summary.doubtful}

    def _regions(self, drawn: np.ndarray | None) -> tuple[Region, ...]:
        regions = self.config.selected_regions
        if len(regions) > 1 or drawn is None:
            return regions
        return (Region(*cv2.boundingRect(drawn)),)


def next_place(places: list[int], current: int) -> int | None:
    """Return the next doubtful place after a frame, starting over at the end."""
    later = [place for place in places if place > current]
    candidates = later or places
    return candidates[0] if candidates else None


def _read(path: Path, flags: int) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise RuntimeError(f"Could not read image: {path}")
    return image
