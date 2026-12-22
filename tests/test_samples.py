"""Tests on the synthetic videos in tests/samples. See generate.py there for the content.

The last test runs the real SAM 2.1 and ProPainter. It is skipped unless
WATERMARK_GPU_TESTS=1, WATERMARK_PROPAINTER_DIR and WATERMARK_PROPAINTER_PYTHON are set.
"""

import json
import os
import shutil
from functools import cache
from pathlib import Path

import cv2
import numpy as np
import pytest
from fakes import FILL, SimulatedProPainter

from watermark_remover.models import PipelineConfig, Region
from watermark_remover.pipeline import WatermarkRemovalPipeline

SAMPLES = Path(__file__).parent / "samples"
INFO = json.loads((SAMPLES / "samples.json").read_text(encoding="utf-8"))
LOGO_WIDTH, LOGO_HEIGHT = INFO["logo_size"]
LOGO_NAMES = sorted(INFO["positions"])
KEYFRAME = 12

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is required")


def _read(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            capture.release()
            return frames
        frames.append(frame)


@cache
def _sample(name: str) -> list[np.ndarray]:
    return _read(SAMPLES / f"{name}.mp4")


@cache
def _overlay(name: str) -> list[np.ndarray]:
    """Return the pixels that differ from the clean video, i.e. the visible overlay."""
    pairs = zip(_sample(name), _sample("clean"), strict=True)
    return [np.abs(marked.astype(int) - clean).max(axis=2) > 40 for marked, clean in pairs]


def _box(position: list[int]) -> Region:
    x, y = position
    return Region(max(0, x - 4), max(0, y - 3), LOGO_WIDTH + 8, LOGO_HEIGHT + 6)


@pytest.mark.parametrize("name", LOGO_NAMES)
def test_logo_is_exactly_where_the_description_says(name: str) -> None:
    assert len(_sample(name)) == INFO["frames"]
    for visible, positions in zip(_overlay(name), INFO["positions"][name], strict=True):
        expected = np.zeros_like(visible)
        for position in positions:
            box = _box(position)
            area = (slice(box.y, box.y + box.height), slice(box.x, box.x + box.width))
            assert visible[area].sum() > 600
            expected[area] = True
        assert (visible & ~expected).sum() < 20


def test_subtitles_change_and_pause() -> None:
    visible = [int(overlay.sum()) for overlay in _overlay("subtitles")]
    shown = {index for start, end, _ in INFO["subtitles"] for index in range(start, end)}
    assert all((count > 600) == (index in shown) for index, count in enumerate(visible))


@needs_ffmpeg
@pytest.mark.parametrize("name", ["jumping", "bouncing", "subtitles"])
def test_moving_overlays_are_replaced_without_touching_the_rest(name: str, tmp_path: Path) -> None:
    masks = tmp_path / "masks"
    masks.mkdir()
    for index, overlay in enumerate(_overlay(name)):
        grown = cv2.dilate(overlay.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
        cv2.imwrite(str(masks / f"{index:06d}.png"), grown)
    (tmp_path / "inference_propainter.py").write_text("# stub", encoding="utf-8")

    config = PipelineConfig(
        input_path=SAMPLES / f"{name}.mp4",
        propainter_dir=tmp_path,
        output_path=tmp_path / "out.mp4",
        report_path=tmp_path / "report.csv",
        mask_dir=masks,
        roi_padding=16,
    )
    WatermarkRemovalPipeline(config, runner=SimulatedProPainter()).run()

    result = _read(config.output_path)
    assert len(result) == INFO["frames"]
    for output, source, overlay in zip(result, _sample(name), _overlay(name), strict=True):
        if overlay.any():
            assert abs(float(output[overlay].mean()) - FILL) < 12
        far = cv2.dilate(overlay.astype(np.uint8), np.ones((41, 41), np.uint8)) == 0
        assert np.abs(output[far].astype(int) - source[far]).mean() < 3


@pytest.mark.skipif(os.environ.get("WATERMARK_GPU_TESTS") != "1", reason="needs GPU and models")
@pytest.mark.parametrize("name", ["static", "jumping", "bouncing", "two_logos", "subtitles"])
def test_real_models_restore_the_clean_picture(name: str, tmp_path: Path) -> None:
    regions = (
        (Region(*INFO["subtitle_box"]),)
        if name == "subtitles"
        else tuple(_box(position) for position in INFO["positions"][name][KEYFRAME])
    )
    config = PipelineConfig(
        input_path=SAMPLES / f"{name}.mp4",
        propainter_dir=Path(os.environ["WATERMARK_PROPAINTER_DIR"]),
        propainter_python=Path(os.environ["WATERMARK_PROPAINTER_PYTHON"]),
        output_path=tmp_path / "out.mp4",
        report_path=tmp_path / "report.csv",
        regions=regions,
        mask_source="sam",
        keyframe=KEYFRAME,
        fp16=True,
    )
    WatermarkRemovalPipeline(config).run()

    frames = zip(_read(config.output_path), _sample("clean"), _overlay(name), strict=True)
    errors = [
        float(np.abs(output[overlay].astype(int) - clean[overlay]).mean())
        for output, clean, overlay in frames
        if overlay.any()
    ]
    # The untouched overlays differ from the clean picture by more than 60.
    assert max(errors) < 25
