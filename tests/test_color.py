import shutil
import subprocess
from pathlib import Path

import pytest

from watermark_remover.color import ColorInfo, OutputSettings, probe_color

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffprobe") is None, reason="FFmpeg is required")


def _clip(path: Path, size: str, tags: str = "") -> Path:
    filters = "format=yuv420p" + (f",setparams={tags}" if tags else "")
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", f"color=red:s={size}:d=0.1"]
        + ["-vf", filters, "-c:v", "libx264", str(path)],
        check=True,
    )
    return path


@needs_ffmpeg
def test_missing_matrix_is_guessed_like_a_player_does(tmp_path: Path) -> None:
    clip = _clip(tmp_path / "a.mp4", "320x240", "colorspace=unknown")
    assert probe_color(clip, 1080).matrix == "bt709"
    assert probe_color(clip, 480).matrix == "smpte170m"


@needs_ffmpeg
def test_tags_are_read_from_the_file(tmp_path: Path) -> None:
    tags = "colorspace=bt2020nc:color_primaries=bt2020:color_trc=arib-std-b67"
    color = probe_color(_clip(tmp_path / "a.mp4", "320x240", tags), 1080)
    assert color == ColorInfo("bt2020nc", "bt2020", "arib-std-b67", 8)
    assert color.hdr and color.scale_matrix == "bt2020"


def test_unreadable_file_falls_back_to_the_guess(tmp_path: Path) -> None:
    assert probe_color(tmp_path / "missing.mp4", 1080) == ColorInfo("bt709")


def test_eight_bits_are_always_written_as_bt709() -> None:
    hdr = ColorInfo("bt2020nc", "bt2020", "smpte2084", 10)
    plain = " ".join(OutputSettings("h264", 18, hdr).encoder_args())
    deep = " ".join(OutputSettings("h265-10bit", 18, hdr).encoder_args())
    assert "colorspace=bt709" in plain and "yuv420p," in plain
    assert "colorspace=bt2020nc" in deep and "yuv420p10le" in deep and "smpte2084" in deep


def test_rare_matrix_does_not_break_the_filter() -> None:
    args = " ".join(OutputSettings("h265-10bit", 18, ColorInfo("gbr")).encoder_args())
    assert "out_color_matrix=bt709" in args and "colorspace=bt709" in args
