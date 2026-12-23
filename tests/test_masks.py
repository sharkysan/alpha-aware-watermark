from pathlib import Path

import cv2
import numpy as np
import pytest

from watermark_remover.masks import (
    load_frame_mask,
    load_key_mask,
    region_mask,
    split_by_region,
)
from watermark_remover.models import Region


def test_region_mask_has_expected_support():
    mask = region_mask(10, 10, Region(2, 3, 4, 2), feather_sigma=0)
    assert int((mask > 0).sum()) == 8


def test_load_frame_mask_resizes(tmp_path: Path):
    source = np.full((2,2), 255, dtype=np.uint8)
    cv2.imwrite(str(tmp_path/"00000.png"), source)

    mask = load_frame_mask(tmp_path, 0, 4, 4)

    assert mask is not None
    assert mask.shape == (4,4)
    assert np.all(mask == 255)


def test_key_mask_is_scaled_and_cleaned(tmp_path: Path) -> None:
    drawing = np.full((20, 40), 30, np.uint8)  # Grey noise, as a JPEG leaves behind.
    drawing[5:10, 10:20] = 250
    cv2.imwrite(str(tmp_path / "mask.png"), drawing)
    mask = load_key_mask(tmp_path / "mask.png", 80, 40)
    assert mask.shape == (40, 80)
    assert set(np.unique(mask)) == {0, 255}
    assert (mask > 0).sum() == 4 * 50


@pytest.mark.parametrize(("size", "message"), [((20, 20), "another shape"), ((20, 40), "empty")])
def test_unusable_key_mask_is_explained(tmp_path: Path, size, message: str) -> None:
    cv2.imwrite(str(tmp_path / "mask.png"), np.zeros(size, np.uint8))
    with pytest.raises(ValueError, match=message):
        load_key_mask(tmp_path / "mask.png", 80, 40)


def test_drawn_pieces_go_to_their_box() -> None:
    boxes = [Region(0, 0, 20, 10), Region(60, 0, 20, 10), Region(0, 30, 5, 5)]
    mask = np.zeros((40, 80), np.uint8)
    mask[2:5, 2:8] = mask[2:5, 62:70] = 255
    mask[14:17, 5:9] = 255  # Outside of all boxes, nearest to the first.
    first, second, third = split_by_region(mask, boxes)
    assert first[3, 4] and first[15, 6] and not first[3, 65]
    assert second[3, 65] and second.sum() == 24
    assert not third.any()
    assert len(split_by_region(mask, [])) == 1
