"""Whole-pipeline tests with real FFmpeg and simulated ProPainter and SAM 2.1."""

import csv
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest
from fakes import SimulatedProPainter

from watermark_remover.cancellation import CancelToken, PipelineCancelled
from watermark_remover.models import PipelineConfig, Region
from watermark_remover.pipeline import WatermarkRemovalPipeline
from watermark_remover.sam21 import TrackSummary

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is required")

FRAMES = 12
SIZE = (320, 240)
LOGO = Region(200, 30, 60, 24)
FAR_LOGO = Region(20, 200, 40, 20)


class SimulatedSam:
    def __init__(self) -> None:
        self.calls: list[tuple[int, tuple[Region, ...]]] = []
        self.closed = False

    def track(self, frame_paths, keyframe, regions, output_dir, *, on_progress, cancel):
        self.calls.append((keyframe, tuple(regions)))
        output_dir.mkdir(parents=True, exist_ok=True)
        for index in range(len(frame_paths)):
            mask = np.zeros((SIZE[1], SIZE[0]), np.uint8)
            for region in regions:
                mask[region.y : region.y + region.height, region.x : region.x + region.width] = 255
            cv2.imwrite(str(output_dir / f"{index:06d}.png"), mask)
            on_progress(index + 1, len(frame_paths))
        return TrackSummary()

    def close(self) -> None:
        self.closed = True


@pytest.fixture
def config(tmp_path: Path) -> PipelineConfig:
    frames = tmp_path / "source"
    frames.mkdir()
    for index in range(FRAMES):
        frame = np.full((SIZE[1], SIZE[0], 3), 90, np.uint8)
        for region in (LOGO, FAR_LOGO):
            frame[region.y : region.y + region.height, region.x : region.x + region.width] = 230
        cv2.imwrite(str(frames / f"{index:05d}.png"), frame)
    video = tmp_path / "clip.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-framerate", "25", "-i", str(frames / "%05d.png")]
        + ["-f", "lavfi", "-t", "0.3", "-i", "sine=frequency=440"]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(video)],
        check=True,
    )
    propainter = tmp_path / "ProPainter"
    propainter.mkdir()
    (propainter / "inference_propainter.py").write_text("# stub", encoding="utf-8")
    return PipelineConfig(
        input_path=video,
        propainter_dir=propainter,
        output_path=tmp_path / "out.mp4",
        report_path=tmp_path / "report.csv",
        region=LOGO,
        roi_padding=8,
    )


def _replace(config: PipelineConfig, **changes) -> PipelineConfig:
    return PipelineConfig(**{**config.__dict__, **changes})


def _read_video(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            return frames
        frames.append(frame)


def _mean(frame: np.ndarray, region: Region) -> float:
    rows = slice(region.y + 4, region.y + region.height - 4)
    return float(frame[rows, region.x + 4 : region.x + region.width - 4].mean())


def test_static_watermark_is_removed_from_every_frame(config: PipelineConfig) -> None:
    runner = SimulatedProPainter()
    WatermarkRemovalPipeline(config, runner=runner).run()

    frames = _read_video(config.output_path)
    # The audio track is shorter than the video and must not cut frames off.
    assert len(frames) == FRAMES
    assert all(abs(_mean(frame, LOGO) - 90) < 6 for frame in frames)
    assert all(_mean(frame, FAR_LOGO) > 200 for frame in frames)
    mux = [c for c in runner.commands if c[0] == "ffmpeg"][-1]
    assert mux[mux.index("-c:v") + 1] == "copy"
    with config.report_path.open(encoding="utf-8") as file:
        assert len(list(csv.DictReader(file))) == FRAMES


def test_sam_masks_drive_inpainting_for_several_regions(config: PipelineConfig) -> None:
    sam, runner = SimulatedSam(), SimulatedProPainter()
    updates = []
    sam_config = _replace(
        config, region=None, regions=(LOGO, FAR_LOGO), mask_source="sam", keyframe=99, resize_ratio=1.0
    )
    WatermarkRemovalPipeline(
        sam_config, runner=runner, segmenter=sam, progress_reporter=updates.append
    ).run()

    assert sam.calls == [(FRAMES - 1, (LOGO, FAR_LOGO))]
    assert sam.closed
    for frame in _read_video(config.output_path):
        assert abs(_mean(frame, LOGO) - 90) < 6 and abs(_mean(frame, FAR_LOGO) - 90) < 6
    fractions = [update.fraction for update in updates]
    assert fractions == sorted(fractions) and fractions[-1] == 1.0


def test_analytic_recovery_is_still_available(config: PipelineConfig) -> None:
    WatermarkRemovalPipeline(
        _replace(config, recovery="analytic"), runner=SimulatedProPainter()
    ).run()
    assert len(_read_video(config.output_path)) == FRAMES


def test_stop_request_ends_the_run_without_output(config: PipelineConfig) -> None:
    token = CancelToken()

    def stop_at_inpainting(update) -> None:
        if update.stage == "processing":
            token.cancel()

    with pytest.raises(PipelineCancelled):
        WatermarkRemovalPipeline(
            config,
            runner=SimulatedProPainter(token),
            progress_reporter=stop_at_inpainting,
            cancel=token,
        ).run()
    assert not config.output_path.exists()


def test_resume_skips_sam_tracking_that_already_finished(config: PipelineConfig) -> None:
    class FailingProPainter(SimulatedProPainter):
        def run(self, args, cwd=None, on_line=None):
            if args[0] != "ffmpeg":
                raise RuntimeError("out of memory")
            super().run(args, cwd, on_line)

    resumable = _replace(config, mask_source="sam", resume=True)
    with pytest.raises(RuntimeError, match="out of memory"):
        WatermarkRemovalPipeline(
            resumable, runner=FailingProPainter(), segmenter=SimulatedSam()
        ).run()

    second = SimulatedSam()
    WatermarkRemovalPipeline(resumable, runner=SimulatedProPainter(), segmenter=second).run()
    assert second.calls == []
    assert len(_read_video(config.output_path)) == FRAMES


def test_only_the_chosen_part_is_processed(config: PipelineConfig) -> None:
    sam = SimulatedSam()
    part = _replace(config, mask_source="sam", frame_range=(3, 9), keyframe=5)
    WatermarkRemovalPipeline(part, runner=SimulatedProPainter(), segmenter=sam).run()
    assert sam.calls == [(2, (LOGO,))]
    frames = _read_video(config.output_path)
    assert len(frames) == 6
    assert all(abs(_mean(frame, LOGO) - 90) < 6 for frame in frames)


def test_own_masks_keep_their_numbers_in_a_part(config: PipelineConfig, tmp_path: Path) -> None:
    masks = tmp_path / "masks"
    masks.mkdir()
    for index in range(FRAMES):
        mask = np.zeros((SIZE[1], SIZE[0]), np.uint8)
        if index >= 6:
            mask[LOGO.y : LOGO.y + LOGO.height, LOGO.x : LOGO.x + LOGO.width] = 255
        cv2.imwrite(str(masks / f"{index:06d}.png"), mask)
    part = _replace(config, mask_dir=masks, frame_range=(4, 8))
    WatermarkRemovalPipeline(part, runner=SimulatedProPainter()).run()
    removed = [abs(_mean(frame, LOGO) - 90) < 6 for frame in _read_video(config.output_path)]
    assert removed == [False, False, True, True]


@pytest.mark.parametrize("frame_range", [(5, 5), (-1, 4), (8, 12)])
def test_invalid_part_is_rejected(config: PipelineConfig, frame_range: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="frame_range"):
        _replace(config, mask_source="sam", frame_range=frame_range, keyframe=2).validate()
