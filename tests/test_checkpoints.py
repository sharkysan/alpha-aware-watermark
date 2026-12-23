from pathlib import Path

import pytest

from watermark_remover.checkpoints import CheckpointStore, build_checkpoint_fingerprint
from watermark_remover.chunks import FrameChunk
from watermark_remover.models import PipelineConfig, QualityMetrics, Region


def _config(tmp_path: Path, **overrides) -> PipelineConfig:
    input_path = tmp_path / "input.mp4"
    if not input_path.exists():
        input_path.write_bytes(b"video")
    values = {
        "input_path": input_path,
        "propainter_dir": tmp_path / "ProPainter",
        "output_path": tmp_path / "out.mp4",
        "report_path": tmp_path / "report.csv",
        "resume": True,
        "checkpoint_dir": tmp_path / "checkpoints",
    }
    values.update(overrides)
    return PipelineConfig(**values)


def _metrics(start: int, end: int) -> list[QualityMetrics]:
    return [
        QualityMetrics(
            frame_index=index,
            support_pixels=100,
            residual_pixels=10,
            mean_alpha=0.5,
            mean_confidence=0.8,
        )
        for index in range(start, end)
    ]


def test_fingerprint_changes_with_processing_settings(tmp_path: Path) -> None:
    base = _config(tmp_path)
    changed = _config(tmp_path, region=Region(10, 20, 30, 40))

    assert build_checkpoint_fingerprint(base) != build_checkpoint_fingerprint(changed)


def test_fingerprint_changes_with_the_drawing_and_the_times(tmp_path: Path) -> None:
    drawing = tmp_path / "key.png"
    drawing.write_bytes(b"first")
    seen = {build_checkpoint_fingerprint(_config(tmp_path))}
    seen.add(build_checkpoint_fingerprint(_config(tmp_path, key_mask=drawing)))
    drawing.write_bytes(b"other")
    seen.add(build_checkpoint_fingerprint(_config(tmp_path, key_mask=drawing)))
    seen.add(build_checkpoint_fingerprint(_config(tmp_path, time_ranges=((5.0, float("inf")),))))
    assert len(seen) == 4


def test_prepare_discards_incompatible_checkpoint_state(tmp_path: Path) -> None:
    original = CheckpointStore(_config(tmp_path))
    original.prepare()
    stale_file = original.analytic_dir / "00000.png"
    stale_file.write_bytes(b"old")

    changed = CheckpointStore(_config(tmp_path, temporal_radius=4))
    changed.prepare()

    assert not stale_file.exists()
    assert changed.manifest_path.is_file()


def test_complete_chunk_is_reused_only_with_all_outputs(tmp_path: Path) -> None:
    store = CheckpointStore(_config(tmp_path))
    store.prepare()
    chunk = FrameChunk(process_start=2, process_end=4, load_start=0, load_end=6)
    metrics = _metrics(2, 4)

    for index in range(2, 4):
        (store.analytic_dir / f"{index:05d}.png").write_bytes(b"analytic")
        (store.residual_dir / f"{index:05d}.png").write_bytes(b"mask")
    store.save_chunk(chunk, metrics)

    assert store.load_chunk(chunk) == metrics

    (store.residual_dir / "00003.png").unlink()
    assert store.load_chunk(chunk) is None


def test_zero_length_output_invalidates_chunk(tmp_path: Path) -> None:
    store = CheckpointStore(_config(tmp_path))
    store.prepare()
    chunk = FrameChunk(process_start=0, process_end=1, load_start=0, load_end=1)
    metrics = _metrics(0, 1)

    (store.analytic_dir / "00000.png").write_bytes(b"")
    (store.residual_dir / "00000.png").write_bytes(b"mask")
    store.save_chunk(chunk, metrics)

    assert store.load_chunk(chunk) is None


def test_cleanup_removes_checkpoint_directory(tmp_path: Path) -> None:
    store = CheckpointStore(_config(tmp_path))
    store.prepare()

    store.cleanup()

    assert not store.root.exists()


def test_checkpoint_directory_requires_resume(tmp_path: Path) -> None:
    config = PipelineConfig(
        input_path=tmp_path / "input.mp4",
        propainter_dir=tmp_path / "ProPainter",
        output_path=tmp_path / "out.mp4",
        report_path=tmp_path / "report.csv",
        checkpoint_dir=tmp_path / "checkpoints",
    )

    with pytest.raises(ValueError, match="checkpoint_dir"):
        config.validate()


@pytest.mark.parametrize("name", ["...mp4", "clip.mp4", "ä ö: x.mp4".replace(":", "")])
def test_checkpoint_folder_stays_inside_its_parent(tmp_path: Path, name: str) -> None:
    video = tmp_path / "in" / name
    video.parent.mkdir()
    video.write_bytes(b"video")
    keep = tmp_path / "keep.txt"
    keep.write_text("important", encoding="utf-8")
    config = _checkpoint_config(video, tmp_path / "out")
    store = CheckpointStore(config)
    assert store.root.resolve().parent == (tmp_path / "out" / ".alpha_wm_checkpoints").resolve()
    store.prepare()
    store.cleanup()
    assert keep.exists() and video.exists() and not store.root.exists()


def test_videos_with_equal_names_do_not_share_checkpoints(tmp_path: Path) -> None:
    roots = set()
    for name in ("clip.mp4", "clip.mov"):
        (tmp_path / name).write_bytes(b"video")
        roots.add(CheckpointStore(_checkpoint_config(tmp_path / name, tmp_path / "out")).root)
    assert len(roots) == 2


def _checkpoint_config(video: Path, output: Path) -> PipelineConfig:
    return PipelineConfig(
        input_path=video,
        propainter_dir=video.parent,
        output_path=output / "clean.mp4",
        report_path=output / "report.csv",
        resume=True,
    )
