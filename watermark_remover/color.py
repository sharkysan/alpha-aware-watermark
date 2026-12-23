"""How a video stores its colours, and in which format the result is written."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

OUTPUT_FORMATS = ("h264", "h265", "h265-10bit")
MAX_QUALITY = 40

_HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}
# FFmpeg's scale filter has its own names for some matrices.
_SCALE_NAMES = {"bt2020nc": "bt2020", "bt2020c": "bt2020", "bt470bg": "bt470"}
_SCALE_MATRICES = {"bt709", "fcc", "bt470", "smpte170m", "smpte240m", "bt2020"}


@dataclass(frozen=True)
class ColorInfo:
    """Colour tags of a video stream; an empty tag is missing in the file."""

    matrix: str = "bt709"
    primaries: str = ""
    transfer: str = ""
    bits: int = 8

    @property
    def hdr(self) -> bool:
        return self.transfer in _HDR_TRANSFERS

    @property
    def scale_matrix(self) -> str:
        """The matrix as the scale filter calls it; 'auto' for RGB and rare ones."""
        name = _SCALE_NAMES.get(self.matrix, self.matrix)
        return name if name in _SCALE_MATRICES else "auto"


@dataclass(frozen=True)
class OutputSettings:
    """Codec and quality of the finished video."""

    format: str = "h264"
    quality: int = 18
    color: ColorInfo = ColorInfo()

    @property
    def deep(self) -> bool:
        """Whether frames keep more than 8 bits per channel on their way through."""
        return self.format == "h265-10bit"

    def encoder_args(self) -> list[str]:
        """Return the FFmpeg options that turn RGB frames into the finished stream."""
        # Eight bits are always written as BT.709, which every player understands.
        color = self.color if self.deep else ColorInfo("bt709", "bt709", "bt709")
        pixels = "yuv420p10le" if self.deep else "yuv420p"
        if self.format == "h264":
            codec = ["-c:v", "libx264"]
        else:
            # Apple players only accept H.265 with this tag.
            codec = ["-c:v", "libx265", "-tag:v", "hvc1", "-x265-params", "log-level=error"]
        matrix = color.scale_matrix if color.scale_matrix != "auto" else "bt709"
        # The encoder copies the tags of the frames, so the frames must carry them.
        tags = [f"colorspace={color.matrix if matrix == color.scale_matrix else matrix}"]
        tags += [f"color_primaries={color.primaries}"] if color.primaries else []
        tags += [f"color_trc={color.transfer}"] if color.transfer else []
        scale = f"scale=out_color_matrix={matrix}:out_range=tv"
        return [
            *codec,
            "-crf",
            str(self.quality),
            "-preset",
            "medium",
            "-vf",
            f"{scale},format={pixels},setparams={':'.join(tags)}",
        ]


def probe_color(path: Path, height: int) -> ColorInfo:
    """Read the colour tags; a missing matrix is guessed from the size, as players do."""
    guess = "bt709" if height > 576 else "smpte170m"
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"]
            + ["stream=pix_fmt,color_space,color_primaries,color_transfer", "-of", "json"]
            + [str(path)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        stream = json.loads(result.stdout)["streams"][0]
    except (OSError, subprocess.SubprocessError, ValueError, LookupError):
        return ColorInfo(guess)

    def tag(name: str) -> str:
        value = str(stream.get(name, ""))
        return "" if value in ("unknown", "reserved", "N/A") else value

    pixels = str(stream.get("pix_fmt", ""))
    bits = next((n for n in (16, 14, 12, 10) if pixels.endswith((f"p{n}le", f"p{n}be"))), 8)
    if pixels.startswith("p010"):
        bits = 10
    return ColorInfo(
        tag("color_space") or guess, tag("color_primaries"), tag("color_transfer"), bits
    )
