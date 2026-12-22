from pathlib import Path

import cv2
import numpy as np

from watermark_remover.models import Region
from watermark_remover.roi import (
    InpaintedPatch,
    blend_patch,
    composite_patches,
    crop_sequence,
    find_mask_rois,
    min_roi_side,
)


def _save(folder: Path, images: list[np.ndarray]) -> list[Path]:
    folder.mkdir()
    paths = []
    for index, image in enumerate(images):
        paths.append(folder / f"{index:05d}.png")
        cv2.imwrite(str(paths[-1]), image)
    return paths


def _mask(shape: tuple[int, int], *boxes: tuple[int, int, int, int]) -> np.ndarray:
    mask = np.zeros(shape, np.uint8)
    for x, y, width, height in boxes:
        mask[y : y + height, x : x + width] = 255
    return mask


def test_rois_cover_all_frames_with_padding_and_clamping(tmp_path: Path) -> None:
    paths = _save(
        tmp_path / "masks",
        [_mask((80, 100), (12, 10, 18, 10)), _mask((80, 100), (25, 15, 15, 10))],
    )
    assert find_mask_rois(paths, 100, 80, padding=8) == [Region(4, 2, 44, 31)]


def test_distant_watermarks_get_separate_rois(tmp_path: Path) -> None:
    paths = _save(tmp_path / "masks", [_mask((200, 400), (10, 10, 20, 10), (350, 170, 20, 10))])
    rois = find_mask_rois(paths, 400, 200, padding=10)
    assert rois == [Region(0, 0, 40, 30), Region(340, 160, 40, 30)]


def test_nearby_watermarks_are_merged(tmp_path: Path) -> None:
    paths = _save(tmp_path / "masks", [_mask((100, 200), (20, 20, 10, 10), (45, 20, 10, 10))])
    assert find_mask_rois(paths, 200, 100, padding=10) == [Region(10, 10, 55, 30)]


def test_empty_masks_yield_no_rois(tmp_path: Path) -> None:
    paths = _save(tmp_path / "masks", [np.zeros((20, 30), np.uint8)])
    assert find_mask_rois(paths, 30, 20, padding=4) == []


def test_small_rois_grow_to_the_minimum_side_inside_the_frame(tmp_path: Path) -> None:
    paths = _save(tmp_path / "masks", [_mask((360, 640), (630, 2, 6, 6))])
    (roi,) = find_mask_rois(paths, 640, 360, padding=4, min_side=min_roi_side(0.5))
    assert (roi.width, roi.height) == (320, 320)
    assert roi.x + roi.width <= 640 and roi.y >= 0
    assert roi.x <= 630 and roi.y <= 2


def test_crop_sequence_reports_whether_the_mask_has_pixels(tmp_path: Path) -> None:
    frame = np.arange(10 * 12 * 3, dtype=np.uint8).reshape(10, 12, 3)
    frames = _save(tmp_path / "frames", [frame])
    masks = _save(tmp_path / "masks", [_mask((10, 12), (4, 3, 5, 4))])

    roi = Region(x=3, y=2, width=7, height=6)
    assert crop_sequence(frames, masks, roi, tmp_path / "cf", tmp_path / "cm")
    cropped = cv2.imread(str(tmp_path / "cf" / "00000.png"))
    np.testing.assert_array_equal(cropped, frame[2:8, 3:10])

    empty = Region(x=0, y=0, width=3, height=2)
    assert not crop_sequence(frames, masks, empty, tmp_path / "ef", tmp_path / "em")


def test_blend_replaces_masked_pixels_and_leaves_the_rest_of_the_roi() -> None:
    frame = np.full((60, 80, 3), 100, np.uint8)
    patch = np.full((50, 70, 3), 200, np.uint8)
    blend_patch(frame, patch, _mask((60, 80), (30, 20, 10, 10)), Region(5, 5, 70, 50))
    assert (frame[20:30, 30:40] == 200).all()
    assert (frame[:8] == 100).all() and (frame[:, :18] == 100).all()
    assert (frame[45:] == 100).all() and (frame[:, 55:] == 100).all()


def test_composite_uses_the_patch_that_covers_each_frame(tmp_path: Path) -> None:
    frames = _save(tmp_path / "frames", [np.full((40, 40, 3), 10, np.uint8)] * 3)
    masks = _save(tmp_path / "masks", [_mask((40, 40), (15, 15, 5, 5))] * 3)
    patch = _save(tmp_path / "patch", [np.full((40, 40, 3), 250, np.uint8)] * 2)

    composite_patches(
        frames, masks, [InpaintedPatch(1, Region(0, 0, 40, 40), patch)], tmp_path / "out"
    )

    centre = [
        int(cv2.imread(str(tmp_path / "out" / f"{index:06d}.png"))[17, 17, 0]) for index in range(3)
    ]
    assert centre == [10, 250, 250]
