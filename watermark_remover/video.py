from __future__ import annotations

from pathlib import Path

import cv2

from .color import ColorInfo, OutputSettings
from .ports import CommandRunner


def probe_video(path: Path) -> tuple[int, int, float, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    return width, height, fps, frame_count


def extract_frames(
    input_path: Path,
    output_dir: Path,
    runner: CommandRunner,
    frame_range: tuple[int, int] | None = None,
    *,
    color: ColorInfo | None = None,
    deep: bool = False,
    suffix: str = ".png",
) -> list[Path]:
    """Write the video, or only the frames from start up to but not including end.

    ``deep`` keeps 16 bits per channel, for sources with more than 8.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    filters: list[str] = []
    limit: list[str] = []
    if frame_range is not None:
        start, end = frame_range
        filters.append(f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS")
        limit = ["-frames:v", str(end - start)]
    # FFmpeg reads untagged video as BT.601, but players show HD video as BT.709.
    matrix = (color or ColorInfo()).scale_matrix
    quality: list[str] = []
    if suffix == ".png":
        filters.append(f"scale=in_color_matrix={matrix}")
        filters.append(f"format={'rgb48be' if deep else 'rgb24'}")
    else:
        # A JPEG always uses BT.601 and the full range.
        filters.append(f"scale=in_color_matrix={matrix}:out_color_matrix=bt601:out_range=pc")
        filters.append("format=yuvj420p")
        quality = ["-q:v", "2"]
    runner.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(input_path),
            "-vf",
            ",".join(filters),
            *limit,
            *quality,
            str(output_dir / f"%06d{suffix}"),
        ]
    )
    frames = sorted(output_dir.glob(f"*{suffix}"))
    if not frames:
        raise RuntimeError("FFmpeg extracted no frames.")
    return frames


def encode_frames(
    frames_dir: Path,
    output_path: Path,
    fps: float,
    runner: CommandRunner,
    *,
    pattern: str = "%06d.png",
    start_number: int = 0,
    settings: OutputSettings | None = None,
) -> Path:
    """Encode an image sequence into a video at the source frame rate."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    runner.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            f"{fps:.8f}",
            "-start_number",
            str(start_number),
            "-i",
            str(frames_dir / pattern),
            *(settings or OutputSettings()).encoder_args(),
            str(output_path),
        ]
    )
    return output_path


def mux_original_audio(
    generated_video: Path,
    original_video: Path,
    output_path: Path,
    runner: CommandRunner,
    time_range: tuple[float, float] | None = None,
) -> None:
    """Add the source audio without encoding the finished video a second time.

    ``time_range`` is the start and the length in seconds when only a part was processed.
    """
    part: list[str] = []
    if time_range is not None:
        part = ["-ss", f"{time_range[0]:.6f}", "-t", f"{time_range[1]:.6f}"]
    runner.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(generated_video),
            *part,
            "-i",
            str(original_video),
            "-map",
            "0:v:0",
            "-map",
            "1:a?",
            "-c:v",
            "copy",
            "-c:a",
            # A cut between two audio packets needs new packets; a full copy does not.
            *(["copy"] if time_range is None else ["aac", "-b:a", "192k"]),
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )
