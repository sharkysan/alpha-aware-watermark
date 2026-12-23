import shutil
from pathlib import Path

import cv2
import numpy as np
import pytest

from watermark_remover.cancellation import CancelToken, PipelineCancelled
from watermark_remover.infra import SubprocessCommandRunner
from watermark_remover.models import PipelineConfig, Region
from watermark_remover.progress import ignore_progress
from watermark_remover.review import MaskReview, next_place
from watermark_remover.sam21 import TrackSummary
from watermark_remover.scenes import Scene

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is required")

CLIP = Path(__file__).parent / "samples" / "jumping.mp4"  # 75 frames, 480 x 270
SHAPE = (270, 480)
BOX = Region(340, 16, 124, 34)


class RecordingSegmenter:
    """Writes the drawn mask, or a full box, and remembers which frames it was asked for."""

    def __init__(self) -> None:
        self.calls: list[tuple[int, int]] = []
        self.own: list[np.ndarray | None] = []
        self.doubtful: tuple[int, ...] = ()

    def track(self, paths, keyframe, regions, output_dir, *, key_mask, own_mask, on_progress, cancel):
        self.calls.append((int(paths[0].stem) - 1 + keyframe, len(paths)))
        self.own.append(own_mask)
        output_dir.mkdir(parents=True)
        mask = np.zeros(SHAPE, np.uint8)
        mask[BOX.y : BOX.y + BOX.height, BOX.x : BOX.x + BOX.width] = 255
        for index in range(len(paths)):
            cancel.raise_if_cancelled()
            cv2.imwrite(str(output_dir / f"{index:06d}.png"), mask if key_mask is None else key_mask)
            on_progress(index + 1, len(paths))
        return TrackSummary(reused=len(self.doubtful), doubtful=self.doubtful)


def _review(tmp_path: Path, segmenter: RecordingSegmenter, **options) -> MaskReview:
    config = PipelineConfig(
        input_path=CLIP,
        propainter_dir=tmp_path,
        output_path=tmp_path / "out.mp4",
        report_path=tmp_path / "report.csv",
        regions=(BOX,),
        mask_source="sam",
        **{"keyframe": 12, **options},
    )
    review = MaskReview(config)
    review.track(segmenter, SubprocessCommandRunner(), ignore_progress, CancelToken())
    return review


def _drawing(size: int) -> np.ndarray:
    mask = np.zeros(SHAPE, np.uint8)
    mask[100 : 100 + size, 100 : 100 + size] = 255
    return mask


def test_every_frame_gets_a_mask_and_a_picture(tmp_path: Path) -> None:
    segmenter = RecordingSegmenter()
    review = _review(tmp_path, segmenter)
    assert segmenter.calls == [(12, 75)]
    assert (review.span, review.keyframe, review.corrected) == (Scene(0, 75), 12, set())
    assert review.mask(74)[20, 350] == 255
    assert review.frame_rgb(74).shape == (*SHAPE, 3)
    folder = review.directory
    review.close()
    assert not folder.exists()


def test_only_the_chosen_times_are_tracked(tmp_path: Path) -> None:
    segmenter = RecordingSegmenter()
    review = _review(tmp_path, segmenter, time_ranges=((1.0, 2.0),))
    assert review.span == Scene(12, 50) and segmenter.calls == [(12, 38)]
    assert review.covers([Scene(25, 50)]) and not review.covers([Scene(25, 51)])
    assert min(path.stem for path in review.directory.iterdir()) == "000012"


def test_a_correction_reaches_half_way_to_the_next_corrected_frame(tmp_path: Path) -> None:
    segmenter = RecordingSegmenter()
    review = _review(tmp_path, segmenter)
    steps = (segmenter, ignore_progress, CancelToken())
    review.correct(60, _drawing(60), *steps)
    assert segmenter.calls[-1] == (60, 75 - 37)
    assert segmenter.own[-1] is not None and segmenter.own[-1][20, 350] == 255
    review.correct(40, _drawing(50), *steps)
    assert segmenter.calls[-1] == (40, 51 - 27)

    sizes = [int(np.count_nonzero(review.mask(index))) for index in range(75)]
    box = BOX.width * BOX.height
    assert sizes == [box] * 27 + [50 * 50] * 24 + [60 * 60] * 24
    assert review.corrected == {40, 60}


def test_correcting_the_same_frame_again_remembers_the_first_mask(tmp_path: Path) -> None:
    segmenter = RecordingSegmenter()
    review = _review(tmp_path, segmenter)
    for size in (40, 30):
        review.correct(50, _drawing(size), segmenter, ignore_progress, CancelToken())
    first, second = segmenter.own[1:]
    assert first is not None and second is not None and (first == second).all()


def test_stopping_a_correction_keeps_the_old_masks(tmp_path: Path) -> None:
    segmenter = RecordingSegmenter()
    review = _review(tmp_path, segmenter)
    token = CancelToken()
    token.cancel()
    with pytest.raises(PipelineCancelled):
        review.correct(60, _drawing(60), segmenter, ignore_progress, token)
    assert review.mask(60)[20, 350] == 255 and review.corrected == set()


def test_places_where_the_mask_may_be_wrong(tmp_path: Path) -> None:
    segmenter = RecordingSegmenter()
    segmenter.doubtful = (20, 21, 22, 50)
    review = _review(tmp_path, segmenter)
    assert review.doubtful_places() == [20, 50]
    segmenter.doubtful = ()
    # Much smaller than elsewhere, so the correction's surroundings are worth a look too.
    review.correct(70, _drawing(20), segmenter, ignore_progress, CancelToken())
    assert review.doubtful_places() == [20, 42]


def test_next_place_starts_over_at_the_end() -> None:
    assert [next_place([5, 40], current) for current in (0, 5, 40)] == [5, 40, 5]
    assert next_place([], 3) is None


def test_mask_drawn_before_the_check_counts_as_corrected(tmp_path: Path) -> None:
    cv2.imwrite(str(tmp_path / "key.png"), _drawing(60))
    review = _review(tmp_path, RecordingSegmenter(), key_mask=tmp_path / "key.png")
    assert review.corrected == {12} and review.mask(0)[120, 120] == 255
