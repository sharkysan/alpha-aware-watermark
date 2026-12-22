from contextlib import nullcontext
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import pytest

from watermark_remover import sam21
from watermark_remover.cancellation import CancelToken, PipelineCancelled
from watermark_remover.models import Region
from watermark_remover.sam21 import Sam21Segmenter, choose_mask, plan_windows

SHAPE = (40, 60)
BOX = Region(10, 10, 20, 8)


class FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def __gt__(self, other: float) -> "FakeTensor":
        return FakeTensor(self.array > other)

    def cpu(self) -> "FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self.array


class FakePredictor:
    """Tracks the prompted box perfectly, except on frames listed as lost."""

    def __init__(self, lost_brightness: int | None = None) -> None:
        self.lost_brightness = lost_brightness
        self.mask_prompts = 0

    def init_state(self, folder: str, **_: object) -> dict[str, object]:
        frames = [cv2.imread(str(path)) for path in sorted(Path(folder).glob("*.jpg"))]
        return {"frames": frames, "objects": {}}

    def add_new_points_or_box(self, state, frame_idx, obj_id, box):
        x1, y1, x2, y2 = (int(value) for value in box)
        mask = np.zeros(SHAPE, bool)
        mask[y1:y2, x1:x2] = True
        state["objects"][obj_id] = mask
        return frame_idx, list(state["objects"]), self._logits(state)

    def add_new_mask(self, state, frame_idx, obj_id, mask):
        self.mask_prompts += 1
        state["objects"][obj_id] = mask

    def propagate_in_video(self, state, start_frame_idx, reverse):
        count = len(state["frames"])
        order = range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, count)
        for index in order:
            lost = self.lost_brightness is not None and (
                abs(int(state["frames"][index].mean()) - self.lost_brightness) <= 2
            )
            yield index, list(state["objects"]), self._logits(state, empty=lost)

    @staticmethod
    def _logits(state, empty: bool = False) -> FakeTensor:
        masks = np.stack(list(state["objects"].values()))[:, None]
        return FakeTensor(np.where(masks & (not empty), 5.0, -5.0))


@pytest.fixture
def segmenter(monkeypatch: pytest.MonkeyPatch) -> Sam21Segmenter:
    instance = Sam21Segmenter("tiny")
    instance._predictor = FakePredictor()
    monkeypatch.setattr(instance, "_inference", nullcontext)
    return instance


def _frames(tmp_path: Path, count: int) -> list[Path]:
    paths = []
    for index in range(count):
        paths.append(tmp_path / f"{index:06d}.png")
        cv2.imwrite(str(paths[-1]), np.full((*SHAPE, 3), index * 10, np.uint8))
    return paths


@pytest.mark.parametrize(("keyframe", "count", "size"), [(0, 1, 4), (0, 9, 4), (8, 9, 4), (5, 23, 6)])
def test_windows_cover_every_frame_and_stay_connected(keyframe: int, count: int, size: int) -> None:
    windows = plan_windows(keyframe, count, size)
    covered = {index for start, end, _ in windows for index in range(start, end)}
    assert covered == set(range(count))
    assert all(end - start <= size for start, end, _ in windows)
    forward = [w for w in windows if not w[2]]
    backward = [w for w in windows if w[2]]
    assert all(b[0] == a[1] - 1 for a, b in pairwise(forward))
    assert all(b[1] == a[0] + 1 for a, b in pairwise(backward))


def test_choose_mask_keeps_the_last_good_mask_when_tracking_is_lost() -> None:
    good, lost = np.ones((4, 4), bool), np.zeros((4, 4), bool)
    assert choose_mask(lost, good, reference_area=16) is good
    assert choose_mask(good, lost, reference_area=16) is good


def test_unknown_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="sam_model"):
        Sam21Segmenter("huge")


def test_segment_unions_every_box(segmenter: Sam21Segmenter) -> None:
    other = Region(40, 25, 8, 8)
    mask = segmenter.segment(np.zeros((*SHAPE, 3), np.uint8), [BOX, other])
    assert mask[12, 15] == 255 and mask[28, 44] == 255 and mask[2, 2] == 0


def test_track_writes_all_masks_across_windows(
    segmenter: Sam21Segmenter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sam21, "WINDOW_FRAMES", 4)
    progress: list[tuple[int, int]] = []
    out = tmp_path / "masks"

    reused = segmenter.track(
        _frames(tmp_path, 11), 5, [BOX], out, on_progress=lambda d, n: progress.append((d, n))
    )

    assert reused == 0
    assert [path.name for path in sorted(out.glob("*.png"))] == [f"{i:06d}.png" for i in range(11)]
    assert all(cv2.imread(str(path), 0)[12, 15] == 255 for path in out.glob("*.png"))
    assert progress[-1] == (11, 11)
    assert segmenter._predictor.mask_prompts > 0


def test_track_reuses_the_previous_mask_when_sam_loses_the_watermark(
    segmenter: Sam21Segmenter, tmp_path: Path
) -> None:
    segmenter._predictor = FakePredictor(lost_brightness=30)
    out = tmp_path / "masks"
    assert segmenter.track(_frames(tmp_path, 6), 0, [BOX], out) == 1
    assert cv2.imread(str(out / "000003.png"), 0)[12, 15] == 255


def test_track_stops_when_cancelled(segmenter: Sam21Segmenter, tmp_path: Path) -> None:
    token = CancelToken()
    with pytest.raises(PipelineCancelled):
        segmenter.track(
            _frames(tmp_path, 6),
            0,
            [BOX],
            tmp_path / "masks",
            on_progress=lambda *_: token.cancel(),
            cancel=token,
        )
