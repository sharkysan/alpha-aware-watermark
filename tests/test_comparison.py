import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from watermark_remover.comparison import make_browser_copy, make_comparison
from watermark_remover.infra import SubprocessCommandRunner
from watermark_remover.video import probe_video

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is required")


def _clip(path: Path, frames: list[int], size: tuple[int, int] = (322, 180)) -> Path:
    folder = path.with_suffix("")
    folder.mkdir()
    for index, level in enumerate(frames):
        picture = np.full((size[1], size[0], 3), level, np.uint8)
        cv2.imwrite(str(folder / f"{index:03d}.png"), picture)
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-framerate", "25", "-i", str(folder / "%03d.png")]
        + ["-c:v", "libx264", "-crf", "5", "-pix_fmt", "yuv420p", str(path)],
        check=True,
    )
    return path


def _levels(path: Path) -> list[tuple[int, int]]:
    capture = cv2.VideoCapture(str(path))
    found = []
    while True:
        ok, frame = capture.read()
        if not ok:
            return found
        half = frame.shape[0] // 2
        found.append((round(float(frame[: half - 4].mean())), round(float(frame[half + 4 :].mean()))))


def test_both_pictures_show_the_same_moment(tmp_path: Path) -> None:
    before = _clip(tmp_path / "a.mp4", [40 + 15 * i for i in range(12)])
    after = _clip(tmp_path / "b.mp4", [45 + 15 * i for i in range(12)])
    view = make_comparison(before, after, tmp_path / "v" / "c.mp4", SubprocessCommandRunner())
    assert probe_video(view)[:2] == (322, 360)
    levels = _levels(view)
    assert len(levels) == 12
    assert all(abs(bottom - top - 5) <= 3 for top, bottom in levels)


def test_a_test_run_is_compared_with_its_own_part(tmp_path: Path) -> None:
    before = _clip(tmp_path / "a.mp4", [40 + 15 * i for i in range(12)])
    after = _clip(tmp_path / "b.mp4", [40 + 15 * i for i in range(4, 9)])
    view = make_comparison(
        before, after, tmp_path / "c.mp4", SubprocessCommandRunner(), frame_range=(4, 9)
    )
    levels = _levels(view)
    assert len(levels) == 5
    assert all(abs(top - bottom) <= 3 for top, bottom in levels)


def test_browser_copy_is_h264(tmp_path: Path) -> None:
    clip = _clip(tmp_path / "a.mp4", [50] * 4)
    copy = make_browser_copy(clip, tmp_path / "copy.mp4", SubprocessCommandRunner())
    codec = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name", "-of", "csv=p=0", str(copy)],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    assert codec == "h264"
