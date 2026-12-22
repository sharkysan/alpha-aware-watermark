"""Small desktop helpers. They act on the computer that runs the UI server."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

_FOLDER_DIALOG = """
import sys, tkinter
from tkinter import filedialog
root = tkinter.Tk()
root.withdraw()
root.attributes("-topmost", True)
print(filedialog.askdirectory(initialdir=sys.argv[1], title="Select output directory"))
"""


def detect_gpu_name() -> str | None:
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    names = result.stdout.strip().splitlines()
    return names[0].strip() if names else None


def choose_folder(initial: Path) -> Path | None:
    """Show the native folder dialog in its own process; Tk must own the main thread."""
    try:
        result = subprocess.run(
            [sys.executable, "-c", _FOLDER_DIALOG, str(initial)],
            check=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        )
    except (subprocess.SubprocessError, OSError) as exc:
        raise RuntimeError("The folder dialog could not be opened. Type the path instead.") from exc
    chosen = result.stdout.strip()
    return Path(chosen) if chosen else None


def open_path(path: Path) -> None:
    """Open a file or folder with the system's default application."""
    if not path.exists():
        raise FileNotFoundError(path)
    if sys.platform == "win32":
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(path)])
