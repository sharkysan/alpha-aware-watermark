import json
from pathlib import Path

import numpy as np
import pytest

from watermark_remover.models import Region
from watermark_remover.overlay_finder import find_static_overlays, sample_video

SAMPLES = Path(__file__).parent / "samples"
INFO = json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))


def _covers(found: Region, position: list[int]) -> bool:
    x, y = position
    width, height = INFO["logo_size"]
    inside = (
        found.x <= x + 6
        and found.y <= y + 6
        and found.x + found.width >= x + width - 6
        and found.y + found.height >= y + height - 6
    )
    return inside and found.width * found.height < 2.2 * width * height


@pytest.mark.parametrize("name", ["static", "two_logos"])
def test_static_logos_are_found(name: str) -> None:
    found = find_static_overlays(sample_video(SAMPLES / f"{name}.mp4"))
    positions = INFO["positions"][name][0]
    assert len(found) == len(positions)
    assert all(any(_covers(region, position) for region in found) for position in positions)


def test_video_without_a_logo_gives_nothing() -> None:
    assert find_static_overlays(sample_video(SAMPLES / "clean.mp4")) == []


def test_still_picture_gives_nothing() -> None:
    picture = np.random.default_rng(1).integers(0, 256, (90, 160, 3), np.uint8)
    assert find_static_overlays([picture] * 12) == []


def test_too_few_frames_give_nothing() -> None:
    assert find_static_overlays([np.zeros((90, 160, 3), np.uint8)] * 3) == []


def test_samples_cover_the_whole_video() -> None:
    assert len(sample_video(SAMPLES / "clean.mp4", count=20)) == 20
