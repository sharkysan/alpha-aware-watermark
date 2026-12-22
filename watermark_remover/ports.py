from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol


class CommandRunner(Protocol):
    def run(
        self,
        args: list[str],
        cwd: Path | None = None,
        on_line: Callable[[str], None] | None = None,
    ) -> None:
        """Run an external command or raise on failure.

        ``on_line`` receives each line the command writes to stderr.
        """


class VideoInpainter(Protocol):
    def inpaint(
        self,
        frames_dir: Path,
        masks_dir: Path,
        output_dir: Path,
        on_progress: Callable[[float], None] | None = None,
    ) -> list[Path]:
        """Return the inpainted frames in display order."""
