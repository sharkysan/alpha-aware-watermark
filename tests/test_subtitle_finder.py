from pathlib import Path

import numpy as np
import pytest

from watermark_remover.models import Region
from watermark_remover.subtitle_finder import (
    SubtitleArea,
    choose_subtitle_area,
    detect_text,
    find_subtitles,
)

SAMPLES = Path(__file__).parent / "samples"
WIDTH, HEIGHT = 1000, 500


def _text(width: int, row: int = 440, centre: int = 500) -> Region:
    return Region(centre - width // 2, row, width, 30)


def _choose(boxes: list[list[Region]]) -> SubtitleArea | None:
    return choose_subtitle_area(list(enumerate(boxes)), WIDTH, HEIGHT)


def test_changing_centred_text_is_found_with_its_widest_frame() -> None:
    found = _choose([[_text(300)], [], [_text(500)], [_text(420)], [_text(120)]])
    assert found is not None
    assert found.keyframe == 2
    assert found.region == Region(242, 432, 516, 46)


def test_a_rare_second_line_belongs_to_the_area() -> None:
    lines = [[_text(300)], [_text(500), _text(350, row=400)], [_text(420)], [_text(120)]]
    found = _choose(lines)
    assert found is not None and found.region.y == 392 and found.region.height == 86


@pytest.mark.parametrize(
    "boxes",
    [
        pytest.param([[_text(300)]] * 8, id="text that never changes"),
        pytest.param([[_text(w, 20, 880)] for w in (120, 200, 150, 90, 180)], id="corner"),
        pytest.param([[_text(300 + 40 * i, 100 + 60 * i)] for i in range(6)], id="moving sign"),
        pytest.param([[Region(0, 440, w, 30)] for w in (900, 700, 950, 800)], id="cut off"),
        pytest.param([[_text(w)] for w in (40, 60, 90, 30)], id="not wider than high"),
        pytest.param([[_text(300)], [_text(500)], []], id="too rare"),
        pytest.param([], id="no frames"),
    ],
)
def test_other_text_is_not_mistaken_for_subtitles(boxes) -> None:
    assert _choose(boxes) is None


def test_model_reads_the_sample_with_subtitles() -> None:
    steps: list[tuple[int, int]] = []
    found = find_subtitles(SAMPLES / "subtitles.mp4", lambda done, total: steps.append((done, total)))
    assert found is not None
    assert abs(found.region.x - 104) < 8 and abs(found.region.y - 221) < 8
    assert steps[-1][0] == steps[-1][1]


@pytest.mark.parametrize("name", ["static", "jumping", "clean"])
def test_model_finds_no_subtitles_in_other_samples(name: str) -> None:
    assert find_subtitles(SAMPLES / f"{name}.mp4") is None


def test_plain_picture_has_no_text() -> None:
    assert detect_text(np.full((270, 480, 3), 90, np.uint8)) == []
