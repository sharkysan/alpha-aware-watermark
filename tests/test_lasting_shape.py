"""SAM 2.1 often misses letters of thin text. What stays in place in the video completes it."""

from contextlib import nullcontext
from pathlib import Path

import cv2
import numpy as np
import pytest
from test_sam21 import FakePredictor, FakeTensor

from watermark_remover.alpha_recovery import resting_places
from watermark_remover.lasting_shape import complete, find_lasting_shapes
from watermark_remover.models import Region
from watermark_remover.sam21 import Sam21Segmenter

HEIGHT, WIDTH, COUNT = 120, 240, 24
BOX = Region(38, 38, 164, 34)


def _text(words: str = "THIN TEXT") -> np.ndarray:
    picture = np.zeros((HEIGHT, WIDTH), np.uint8)
    cv2.putText(picture, words, (44, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 1, cv2.LINE_AA)
    return picture


def _video(
    words: tuple[str, ...] = ("THIN TEXT",), *, moving: bool = True, places: int = 1
) -> list[np.ndarray]:
    noise = np.random.default_rng(3).integers(0, 200, (HEIGHT, WIDTH + 10 * COUNT, 3), np.uint8)
    scene = cv2.GaussianBlur(noise, (0, 0), 3)
    scene = cv2.normalize(scene, None, 0, 200, cv2.NORM_MINMAX)
    frames = []
    for index in range(COUNT):
        left = 10 * index if moving else 0
        frame = scene[:, left : left + WIDTH].astype(np.float32)
        shown = _text(words[index * len(words) // COUNT])
        opacity = shown[..., None].astype(np.float32) / 255 * 0.55
        opacity = np.roll(opacity, 40 * (index % places), axis=0)
        frames.append(np.rint(frame + opacity * (255 - frame)).astype(np.uint8))
    return frames


def test_the_whole_text_is_found_and_little_else() -> None:
    (shape,) = find_lasting_shapes(_video(), [BOX])
    assert shape is not None
    strokes = _text() > 60
    assert (shape & strokes).sum() >= 0.98 * strokes.sum()
    assert not shape[:36].any() and not shape[76:].any()


@pytest.mark.parametrize(
    "frames",
    [
        _video(("",)),
        _video(moving=False),
        _video(places=3),
        _video(("HELLO THERE", "HELLO HELEN", "HALLO THEO")),
        _video()[:4],
    ],
    ids=["no text", "still picture", "jumping text", "subtitles", "too few frames"],
)
def test_without_a_lasting_text_nothing_is_added(frames: list[np.ndarray]) -> None:
    assert find_lasting_shapes(frames, [BOX]) == [None]


def test_text_that_is_missing_for_a_while_is_found() -> None:
    (shape,) = find_lasting_shapes(_video(("THIN TEXT",) * 3 + ("",)), [BOX])
    assert shape is not None and (shape & (_text() > 60)).sum() >= 0.98 * (_text() > 60).sum()


def test_only_a_mask_at_the_same_place_is_completed() -> None:
    shape = np.zeros((20, 40), bool)
    shape[5:10, 5:35] = True
    part, elsewhere = np.zeros_like(shape), np.zeros_like(shape)
    part[5:10, 20:35] = True
    elsewhere[14:19, 5:35] = True
    assert (complete(part, shape) == shape).all()
    assert (complete(elsewhere, shape) == elsewhere).all()
    assert (complete(part, None) == part).all()


class CarelessPredictor(FakePredictor):
    """Sees only a part of the text, and in every frame a different one."""

    def add_new_points_or_box(self, state, frame_idx, obj_id, box):
        state["objects"][obj_id] = self._part(110)
        return frame_idx, list(state["objects"]), self._logits(state)

    def propagate_in_video(self, state, start_frame_idx, reverse):
        for index, objects, _ in super().propagate_in_video(state, start_frame_idx, reverse):
            part = self._part(60 + 4 * (index % 12))
            yield index, objects, FakeTensor(np.where(part, 5.0, -5.0)[None, None])

    @staticmethod
    def _part(left: int) -> np.ndarray:
        mask = cv2.dilate(_text(), np.ones((5, 5), np.uint8)) > 0
        mask[:, :left] = False
        return mask


@pytest.fixture
def segmenter(monkeypatch: pytest.MonkeyPatch) -> Sam21Segmenter:
    instance = Sam21Segmenter("tiny")
    instance._predictor = CarelessPredictor()
    monkeypatch.setattr(instance, "_inference", nullcontext)
    return instance


def _write(frames: list[np.ndarray], folder: Path) -> list[Path]:
    paths = [folder / f"{index:06d}.png" for index in range(len(frames))]
    for path, frame in zip(paths, frames, strict=True):
        cv2.imwrite(str(path), frame)
    return paths


def test_tracked_masks_cover_the_whole_text_and_rest(
    segmenter: Sam21Segmenter, tmp_path: Path
) -> None:
    out = tmp_path / "masks"
    segmenter.track(_write(_video(), tmp_path), 5, [BOX], out)
    masks = [cv2.imread(str(path), 0) for path in sorted(out.glob("*.png"))]
    strokes = _text() > 60
    assert min(int((mask > 0)[strokes].sum()) for mask in masks) >= 0.98 * strokes.sum()
    # Detail recovery only works when the program sees that the text stays in place.
    assert [len(frames) for _, frames in resting_places(masks)] == [COUNT]


def test_a_mask_drawn_by_hand_is_not_completed(segmenter: Sam21Segmenter, tmp_path: Path) -> None:
    drawn = CarelessPredictor._part(110).astype(np.uint8) * 255
    out = tmp_path / "masks"
    segmenter.track(_write(_video(), tmp_path), 5, [BOX], out, key_mask=drawn)
    mask = cv2.imread(str(out / "000005.png"), 0)
    assert not mask[:, :56].any()


def test_the_preview_is_completed_too(segmenter: Sam21Segmenter) -> None:
    frames = _video()
    mask = segmenter.segment(frames[5], [BOX], find_lasting_shapes(frames, [BOX]))
    strokes = _text() > 60
    assert (mask > 0)[strokes].sum() >= 0.98 * strokes.sum()
