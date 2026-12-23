import math

import pytest

from watermark_remover.scenes import Scene
from watermark_remover.time_ranges import (
    format_time_range,
    frames_in_ranges,
    parse_time_ranges,
    validate_time_ranges,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", ()),
        ("5-12", ((5, 12),)),
        ("0:05-0:12, 1:30-1:45", ((5, 12), (90, 105))),
        ("1:02:03.5 – 1:02:04 ;", ((3723.5, 3724),)),
        ("1:30-", ((90, math.inf),)),
    ],
)
def test_times_are_read_the_way_people_write_them(text: str, expected) -> None:
    assert parse_time_ranges(text) == expected


@pytest.mark.parametrize("text", ["abc", "0:05", "-0:12", "0:12-0:05", "3-3", "0:75-2:00", "1-2-3"])
def test_unreadable_times_are_rejected(text: str) -> None:
    with pytest.raises(ValueError, match='"'):
        parse_time_ranges(text)


def test_negative_times_are_rejected_in_a_configuration() -> None:
    with pytest.raises(ValueError, match="must end after it starts"):
        validate_time_ranges([(-1.0, 2.0)])


@pytest.mark.parametrize("text", ["0:05-0:12.5", "1:30-", "1:02:03.25-2:00:00", "0:00-0:00.04"])
def test_written_times_are_read_again_unchanged(text: str) -> None:
    (value,) = parse_time_ranges(text)
    assert format_time_range(value) == text


def test_times_become_separate_sorted_parts() -> None:
    ranges = ((10.0, 12.0), (0.0, 1.0), (11.0, 13.0), (99.0, 120.0))
    assert frames_in_ranges(ranges, 25.0, 1000) == [Scene(0, 25), Scene(250, 325)]
    assert frames_in_ranges((), 25.0, 1000) == [Scene(0, 1000)]
    assert frames_in_ranges(((39.0, math.inf),), 25.0, 1000) == [Scene(975, 1000)]


def test_times_refer_to_the_source_video_when_only_a_part_is_processed() -> None:
    assert frames_in_ranges(((5.0, 7.0),), 25.0, 50, first_frame=140) == [Scene(0, 35)]
    assert frames_in_ranges(((5.0, 5.5),), 25.0, 50, first_frame=140) == []


@pytest.mark.parametrize(
    ("value", "expected"), [((0.02, 0.03), Scene(0, 2)), ((0.36, 0.38), Scene(8, 10))]
)
def test_a_part_never_consists_of_a_single_frame(value, expected) -> None:
    """ProPainter compares neighbouring frames and fails on one."""
    assert frames_in_ranges((value,), 25.0, 10) == [expected]


def test_common_frame_rates_do_not_add_a_frame() -> None:
    for fps in (23.976023976, 24.0, 29.97002997, 30.0, 59.94005994):
        for frame in (1, 77, 1000, 12345):
            (part,) = frames_in_ranges(((frame / fps, (frame + 10) / fps),), fps, 20000)
            assert part == Scene(frame, frame + 10)
