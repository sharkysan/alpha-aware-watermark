"""Build the video behind the before/after view: both pictures in one file, one above the other."""

from __future__ import annotations

from pathlib import Path

from .color import ColorInfo, probe_color
from .ports import CommandRunner
from .video import probe_video

MAX_WIDTH = 1280


def make_comparison(
    before: Path,
    after: Path,
    output: Path,
    runner: CommandRunner,
    frame_range: tuple[int, int] | None = None,
) -> Path:
    """Stack the source on top of the result.

    A single file cannot get out of step, which two videos in a browser do. It is always
    H.264, so the view also works for formats that the browser cannot play.
    """
    width, height, fps, _ = probe_video(after)
    # Both sides must be even for H.264.
    shown_width = min(MAX_WIDTH, width) // 2 * 2
    shown_height = round(height * shown_width / width / 2) * 2
    trim = ""
    if frame_range is not None:
        trim = f"trim=start_frame={frame_range[0]}:end_frame={frame_range[1]},"

    def picture(color: ColorInfo) -> str:
        return (
            f"scale={shown_width}:{shown_height}:in_color_matrix={color.scale_matrix}"
            ":out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1"
        )

    rate = f"fps={fps:.8f},setpts=PTS-STARTPTS"
    graph = (
        f"[0:v]{trim}{rate},{picture(probe_color(before, height))}[before];"
        f"[1:v]{rate},{picture(probe_color(after, height))}[after];"
        "[before][after]vstack=shortest=1,"
        "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    runner.run(
        ["ffmpeg", "-y", "-i", str(before), "-i", str(after), "-filter_complex", graph, "-an"]
        + ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-g", "25"]
        + ["-movflags", "+faststart", str(output)]
    )
    return output


def make_browser_copy(video: Path, output: Path, runner: CommandRunner) -> Path:
    """Convert a result that not every browser can play into a small H.264 video."""
    width, height, _, _ = probe_video(video)
    matrix = probe_color(video, height).scale_matrix
    runner.run(
        ["ffmpeg", "-y", "-i", str(video), "-map", "0:v:0", "-map", "0:a?", "-vf"]
        + [f"scale={min(MAX_WIDTH, width) // 2 * 2}:-2:in_color_matrix={matrix}"]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20"]
        + ["-c:a", "aac", "-movflags", "+faststart", str(output)]
    )
    return output
