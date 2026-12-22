from pathlib import Path

import cv2
import numpy as np
import pytest

from watermark_remover.batch import find_videos, run_batch, scale_regions
from watermark_remover.cancellation import CancelToken, PipelineCancelled
from watermark_remover.models import PipelineConfig, Region

BOX = Region(40, 20, 16, 8)


def _video(path: Path, size: tuple[int, int] = (64, 48)) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10, size)
    for _ in range(6):
        writer.write(np.zeros((size[1], size[0], 3), np.uint8))
    writer.release()
    return path


def _template(tmp_path: Path) -> PipelineConfig:
    return PipelineConfig(
        input_path=Path("unused"),
        propainter_dir=tmp_path,
        output_path=Path("unused"),
        report_path=Path("unused"),
        regions=(BOX,),
        keyframe=50,
        fp16=True,
    )


def _save(config: PipelineConfig) -> Path:
    config.output_path.write_bytes(b"video")
    return config.output_path


def test_only_source_videos_are_found(tmp_path: Path) -> None:
    for name in ("b.mp4", "a.MOV", "a_alpha_clean.mp4", "notes.txt", "...mp4"):
        (tmp_path / name).write_bytes(b"")
    assert [path.name for path in find_videos(tmp_path)] == ["a.MOV", "b.mp4"]
    with pytest.raises(ValueError, match="does not exist"):
        find_videos(tmp_path / "missing")


def test_boxes_scale_with_the_resolution() -> None:
    assert scale_regions([BOX], (64, 48), (128, 96)) == (Region(80, 40, 32, 16),)
    with pytest.raises(ValueError, match="another shape"):
        scale_regions([BOX], (64, 48), (48, 64))


def test_settings_apply_to_every_video(tmp_path: Path) -> None:
    videos = [_video(tmp_path / "small.avi"), _video(tmp_path / "large.avi", (128, 96))]
    seen: list[PipelineConfig] = []

    def run(config: PipelineConfig) -> Path:
        seen.append(config)
        return _save(config)

    states = list(run_batch(videos, tmp_path / "out", _template(tmp_path), run, drawn_on=(64, 48)))
    assert [item.state for item in states[-1]] == ["done", "done"]
    assert [config.regions for config in seen] == [(BOX,), (Region(80, 40, 32, 16),)]
    assert all(config.keyframe == 5 and config.fp16 for config in seen)


def test_one_failure_does_not_stop_the_others(tmp_path: Path) -> None:
    videos = [_video(tmp_path / f"{name}.avi") for name in "abc"]

    def run(config: PipelineConfig) -> Path:
        if config.input_path.stem == "b":
            raise RuntimeError("ProPainter failed\nlong details")
        return _save(config)

    final = list(run_batch(videos, tmp_path / "out", _template(tmp_path), run))[-1]
    assert [item.state for item in final] == ["done", "failed", "done"]
    assert final[1].message == "ProPainter failed"


def test_finished_videos_are_skipped_on_the_next_run(tmp_path: Path) -> None:
    video = _video(tmp_path / "a.avi")
    list(run_batch([video], tmp_path / "out", _template(tmp_path), _save))

    def unexpected(config: PipelineConfig) -> Path:
        raise AssertionError("must not run again")

    final = list(run_batch([video], tmp_path / "out", _template(tmp_path), unexpected))[-1]
    assert (final[0].state, final[0].message) == ("done", "Result already exists")


def test_stop_ends_the_batch(tmp_path: Path) -> None:
    videos = [_video(tmp_path / f"{name}.avi") for name in "ab"]
    token = CancelToken()

    def run(config: PipelineConfig) -> Path:
        raise PipelineCancelled

    final = list(run_batch(videos, tmp_path / "out", _template(tmp_path), run, cancel=token))[-1]
    assert [item.state for item in final] == ["stopped", "stopped"]


def test_equal_names_with_different_types_get_their_own_results(tmp_path: Path) -> None:
    videos = [_video(tmp_path / "clip.avi"), _video(tmp_path / "clip.mkv")]
    final = list(run_batch(videos, tmp_path / "out", _template(tmp_path), _save))[-1]
    assert [item.message for item in final] == [
        "clip_avi_alpha_clean.mp4",
        "clip_mkv_alpha_clean.mp4",
    ]
