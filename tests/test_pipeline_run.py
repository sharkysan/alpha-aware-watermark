"""Whole-pipeline tests with real FFmpeg and simulated ProPainter and SAM 2.1."""

import csv
import os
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
        self.frames = 0

    def track(self, frame_paths, keyframe, regions, output_dir, *, key_mask, on_progress, cancel):
        self.calls.append((keyframe, tuple(regions)))
        self.frames = len(frame_paths)
        output_dir.mkdir(parents=True, exist_ok=True)
        for index in range(len(frame_paths)):
            mask = np.zeros((SIZE[1], SIZE[0]), np.uint8)
            for region in regions:
                mask[region.y : region.y + region.height, region.x : region.x + region.width] = 255
            if key_mask is not None:
                mask = key_mask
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


def test_resume_skips_finished_inpainting_parts(config: PipelineConfig) -> None:
    """Two chosen times give two parts; the run stops during the second one."""

    class StopsAtSecondPart(SimulatedProPainter):
        def run(self, args, cwd=None, on_line=None):
            if args[0] != "ffmpeg" and self.inpaint_count == 1:
                raise RuntimeError("power cut")
            super().run(args, cwd, on_line)

    resumable = _replace(config, time_ranges=((0, 0.16), (0.32, 9)), resume=True)
    with pytest.raises(RuntimeError, match="power cut"):
        WatermarkRemovalPipeline(resumable, runner=StopsAtSecondPart()).run()
    # The same file uploaded again has a new date.
    os.utime(config.input_path, (1, 1))

    updates = []
    runner = SimulatedProPainter()
    WatermarkRemovalPipeline(resumable, runner=runner, progress_reporter=updates.append).run()
    assert runner.inpaint_count == 1
    assert any("Reusing the finished part" in update.message for update in updates)
    assert _removed(config) == [index < 4 or index >= 8 for index in range(FRAMES)]
    assert not (config.output_path.parent / ".alpha_wm_checkpoints").exists()


def test_other_inpainting_settings_do_not_reuse_parts(config: PipelineConfig) -> None:
    class StopsAtEncoding(SimulatedProPainter):
        def run(self, args, cwd=None, on_line=None):
            if "libx264" in args:
                raise RuntimeError("disk full")
            super().run(args, cwd, on_line)

    resumable = _replace(config, resume=True)
    with pytest.raises(RuntimeError, match="disk full"):
        WatermarkRemovalPipeline(resumable, runner=StopsAtEncoding()).run()
    runner = SimulatedProPainter()
    changed = _replace(resumable, neighbor_length=4)
    WatermarkRemovalPipeline(changed, runner=runner).run()
    assert runner.inpaint_count == 1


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


def _removed(config: PipelineConfig, region: Region = LOGO) -> list[bool]:
    return [abs(_mean(frame, region) - 90) < 6 for frame in _read_video(config.output_path)]


def _write_mask(path: Path, *regions: Region) -> Path:
    mask = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    for region in regions:
        mask[region.y : region.y + region.height, region.x : region.x + region.width] = 255
    cv2.imwrite(str(path), mask)
    return path


def test_watermark_is_removed_only_between_the_chosen_times(config: PipelineConfig) -> None:
    # 25 frames per second: frames 2 and 3, and from frame 8 to the end.
    timed = _replace(config, time_ranges=((0.08, 0.16), (0.32, float("inf"))))
    runner = SimulatedProPainter()
    WatermarkRemovalPipeline(timed, runner=runner).run()

    chosen = [index in (2, 3) or index >= 8 for index in range(FRAMES)]
    frames = _read_video(config.output_path)
    assert len(frames) == FRAMES
    assert [_mean(frame, LOGO) > 200 for frame in frames] == [not inside for inside in chosen]
    assert _removed(config) == chosen
    # Every part is filled on its own: frames outside still show the watermark.
    assert runner.inpaint_count == 2


def test_analytic_recovery_leaves_frames_outside_the_times_alone(config: PipelineConfig) -> None:
    timed = _replace(config, time_ranges=((0.16, 0.32),), recovery="analytic")
    WatermarkRemovalPipeline(timed, runner=SimulatedProPainter()).run()
    with config.report_path.open(encoding="utf-8") as file:
        masked = [int(row["support_pixels"]) > 0 for row in csv.DictReader(file)]
    assert masked == [4 <= index < 8 for index in range(FRAMES)]


def test_sam_tracks_only_from_the_keyframe_to_the_chosen_times(config: PipelineConfig) -> None:
    sam = SimulatedSam()
    timed = _replace(config, mask_source="sam", keyframe=2, time_ranges=((0.16, 0.28),))
    WatermarkRemovalPipeline(timed, runner=SimulatedProPainter(), segmenter=sam).run()
    assert (sam.calls, sam.frames) == ([(0, (LOGO,))], 5)
    assert _removed(config) == [4 <= index < 7 for index in range(FRAMES)]


def test_times_and_a_test_part_work_together(config: PipelineConfig) -> None:
    part = _replace(config, frame_range=(3, 9), time_ranges=((0.2, 0.28),))
    WatermarkRemovalPipeline(part, runner=SimulatedProPainter()).run()
    assert _removed(config) == [False, False, True, True, False, False]


def test_times_outside_the_video_are_rejected_before_the_work(config: PipelineConfig) -> None:
    runner = SimulatedProPainter()
    with pytest.raises(ValueError, match=r"ends after 0\.5 s"):
        WatermarkRemovalPipeline(_replace(config, time_ranges=((5, 6),)), runner=runner).run()
    assert runner.commands == []


@pytest.mark.parametrize("mask_source", ["region", "sam"])
def test_mask_drawn_by_hand_replaces_the_box(
    config: PipelineConfig, tmp_path: Path, mask_source: str
) -> None:
    drawn = _replace(
        config,
        region=None,
        mask_source=mask_source,
        key_mask=_write_mask(tmp_path / "key.png", FAR_LOGO),
    )
    sam = SimulatedSam()
    WatermarkRemovalPipeline(drawn, runner=SimulatedProPainter(), segmenter=sam).run()
    assert _removed(config, FAR_LOGO) == [True] * FRAMES
    assert _removed(config, LOGO) == [False] * FRAMES
    assert sam.calls == ([(0, (FAR_LOGO,))] if mask_source == "sam" else [])


def test_key_mask_must_exist_and_excludes_own_masks(config: PipelineConfig, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="existing image"):
        _replace(config, key_mask=tmp_path / "missing.png").validate()
    mask = _write_mask(tmp_path / "key.png", LOGO)
    with pytest.raises(ValueError, match="together"):
        _replace(config, key_mask=mask, mask_dir=tmp_path).validate()


def _stream(path: Path, entries: str) -> list[str]:
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-of", "csv=p=0"]
    result = subprocess.run(
        [*command, "-show_entries", f"stream={entries}", str(path)],
        check=True, capture_output=True, text=True,
    )
    return result.stdout.strip().split(",")


@pytest.mark.parametrize(
    ("output_format", "expected"),
    [("h264", ["h264", "yuv420p"]), ("h265", ["hevc", "yuv420p"])],
)
def test_result_has_the_chosen_format(config: PipelineConfig, output_format, expected) -> None:
    WatermarkRemovalPipeline(
        _replace(config, output_format=output_format, quality=24), runner=SimulatedProPainter()
    ).run()
    assert _stream(config.output_path, "codec_name,pix_fmt") == expected
    assert _removed(config) == [True] * FRAMES


def test_hdr_video_keeps_its_depth_and_colours(config: PipelineConfig, tmp_path: Path) -> None:
    source = tmp_path / "hdr.mp4"
    tags = "setparams=colorspace=bt2020nc:color_primaries=bt2020:color_trc=smpte2084"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=320x240:d=0.4:r=25"]
        + ["-vf", f"format=yuv420p10le,geq=lum=64+2*X+Y:cb=512:cr=512,{tags}"]
        + ["-c:v", "libx265", "-x265-params", "log-level=error:crf=4", str(source)],
        check=True,
    )
    hdr = _replace(config, input_path=source, output_format="h265-10bit", quality=8)
    WatermarkRemovalPipeline(hdr, runner=SimulatedProPainter()).run()

    entries = "pix_fmt,color_space,color_transfer,color_primaries"
    assert _stream(config.output_path, entries) == _stream(source, entries)

    def luma(path: Path) -> np.ndarray:
        raw = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray10le", "-"],
            check=True, capture_output=True,
        ).stdout
        return np.frombuffer(raw, np.uint16).reshape(-1, SIZE[1], SIZE[0]).astype(int)

    before, after = luma(source), luma(config.output_path)
    # More levels than eight bits can hold, and the same picture away from the logo.
    assert len(np.unique(after[:, 120:])) > 256
    assert np.abs(before[:, 120:] - after[:, 120:]).mean() < 3
    logo = after[:, LOGO.y + 4 : LOGO.y + 20, LOGO.x + 4 : LOGO.x + 56]
    assert float(logo.std()) < 4


def test_ten_bits_need_the_inpaint_method(config: PipelineConfig) -> None:
    with pytest.raises(ValueError, match="10-bit"):
        _replace(config, output_format="h265-10bit", recovery="analytic").validate()
    with pytest.raises(ValueError, match="output_format"):
        _replace(config, output_format="avi").validate()


def test_diffueraser_refines_every_part_and_counts_for_resuming(
    config: PipelineConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from watermark_remover import pipeline

    seen = []

    class Refiner:
        def __init__(self, repo_dir, runner, python) -> None:
            seen.append((repo_dir, python))

        def validate(self) -> None:
            seen.append("validated")

        def refine(self, frames_dir, masks_dir, inpainted, output_dir):
            seen.append(len(inpainted))
            for path in inpainted:
                cv2.imwrite(str(path), np.full_like(cv2.imread(str(path)), 60))
            return inpainted

    monkeypatch.setattr(pipeline, "DiffuEraserAdapter", Refiner)
    refined = _replace(config, engine="diffueraser", diffueraser_dir=tmp_path)
    WatermarkRemovalPipeline(refined, runner=SimulatedProPainter()).run()
    assert seen == [(tmp_path, None), "validated", FRAMES]
    assert all(abs(_mean(frame, LOGO) - 60) < 6 for frame in _read_video(config.output_path))


def test_diffueraser_needs_its_directory(config: PipelineConfig) -> None:
    with pytest.raises(ValueError, match="diffueraser_dir"):
        _replace(config, engine="diffueraser").validate()
