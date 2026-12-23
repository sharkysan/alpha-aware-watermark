import pytest

from watermark_remover.chunks import iter_scene_chunks, plan_inpaint_segments
from watermark_remover.scenes import Scene


def test_chunks_are_bounded_and_do_not_cross_scene_boundaries():
    scene = Scene(10, 35)
    chunks = iter_scene_chunks(scene, chunk_size=8, temporal_radius=2)

    assert [(c.process_start, c.process_end) for c in chunks] == [
        (10, 18),
        (18, 26),
        (26, 34),
        (34, 35),
    ]
    assert all(c.load_start >= scene.start for c in chunks)
    assert all(c.load_end <= scene.end for c in chunks)
    assert all(c.load_length <= c.process_length + 4 for c in chunks)


@pytest.mark.parametrize("chunk_size,radius", [(0, 2), (4, -1)])
def test_invalid_chunk_arguments_raise(chunk_size, radius):
    with pytest.raises(ValueError):
        iter_scene_chunks(Scene(0, 10), chunk_size, radius)


def test_inpaint_segments_group_short_scenes_and_split_long_ones() -> None:
    scenes = [Scene(0, 30), Scene(30, 60), Scene(60, 260), Scene(260, 262)]
    segments = plan_inpaint_segments(scenes, max_length=100, context=8)
    assert [(s.process_start, s.process_end) for s in segments] == [
        (0, 60),
        (60, 160),
        (160, 260),
        (260, 262),
    ]
    assert (segments[1].load_start, segments[1].load_end) == (60, 168)
    # The two-frame tail scene joins its neighbour, so ProPainter still gets enough frames.
    assert (segments[3].load_start, segments[3].load_end) == (252, 262)


def test_short_beginning_joins_the_next_scene() -> None:
    """A part can start just before a cut; ProPainter fails on a single frame."""
    segments = plan_inpaint_segments([Scene(99, 100), Scene(100, 500)], 400, 8)
    assert segments[0].process_start == 99
    assert min(segment.load_length for segment in segments) > 1
    assert segments[-1].process_end == 500
