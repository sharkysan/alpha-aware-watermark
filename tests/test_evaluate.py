import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
from evaluate import evaluate, overlay_areas, ssim_map

rng = np.random.default_rng(5)
ORIGINAL = [rng.integers(40, 200, (60, 80, 3), np.uint8) for _ in range(4)]


def _marked() -> list[np.ndarray]:
    frames = [frame.copy() for frame in ORIGINAL]
    for frame in frames:
        frame[20:40, 30:60] = 255
    return frames


def test_overlay_area_is_where_the_marked_video_differs() -> None:
    areas = overlay_areas(ORIGINAL, _marked())
    assert all(area[22:38, 32:58].mean() > 0.95 for area in areas)
    assert not any(area[:18].any() or area[42:].any() for area in areas)


def test_perfect_result_has_no_error() -> None:
    result = [frame.copy() for frame in ORIGINAL]
    result[0][0, 0] += 1  # Outside the overlay, so it must not count.
    with np.errstate(divide="ignore"):
        values = evaluate(ORIGINAL, result, overlay_areas(ORIGINAL, _marked()))
    assert values["MAE"] == 0 and values["Flicker"] == 0
    assert values["SSIM"] == pytest.approx(1.0)


def test_known_offset_gives_the_expected_values() -> None:
    result = [frame + 10 for frame in ORIGINAL]
    values = evaluate(ORIGINAL, result, overlay_areas(ORIGINAL, _marked()))
    assert values["MAE"] == pytest.approx(10)
    assert values["PSNR"] == pytest.approx(20 * np.log10(255 / 10))
    assert values["Flicker"] == pytest.approx(0)


def test_ssim_drops_when_structure_is_lost() -> None:
    flat = np.full_like(ORIGINAL[0], ORIGINAL[0].mean())
    assert ssim_map(ORIGINAL[0], flat).mean() < 0.2
