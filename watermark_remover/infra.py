from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
import threading
from collections import deque
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO

from .cancellation import CancelToken, PipelineCancelled
from .ports import CommandRunner

_POLL_SECONDS = 0.2
_KEPT_LINES = 60
# Windows reports a failed allocation in native code as an access violation.
_ACCESS_VIOLATION_CODES = {3221225477, -1073741819}
_MEMORY_SIGNS = ("out of memory", "insufficient memory", "paging file is too small", "bad_alloc")
_MEMORY_HINT = (
    "The computer probably ran out of memory. Close other programs, or lower the inpainting "
    "resolution (--resize-ratio), and start again."
)
_TQDM_STEP = re.compile(r"\|\s*(\d+)/(\d+)\s*\[")


class SubprocessCommandRunner:
    """Run external commands so they can be observed and stopped."""

    def __init__(self, cancel: CancelToken | None = None) -> None:
        self._cancel = cancel or CancelToken()

    def run(
        self,
        args: list[str],
        cwd: Path | None = None,
        on_line: Callable[[str], None] | None = None,
    ) -> None:
        self._cancel.raise_if_cancelled()
        process = subprocess.Popen(
            args,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            start_new_session=os.name != "nt",
        )
        stdout: deque[str] = deque(maxlen=_KEPT_LINES)
        stderr: deque[str] = deque(maxlen=_KEPT_LINES)
        readers = [
            _start_reader(process.stdout, stdout, None),
            _start_reader(process.stderr, stderr, on_line),
        ]
        try:
            while True:
                try:
                    process.wait(timeout=_POLL_SECONDS)
                    break
                except subprocess.TimeoutExpired:
                    self._cancel.raise_if_cancelled()
        except BaseException:
            _stop_process_tree(process)
            raise
        finally:
            for reader in readers:
                reader.join(timeout=5)

        if process.returncode != 0:
            if self._cancel.cancelled:
                raise PipelineCancelled
            details = "\n".join(stderr or stdout).strip()
            message = (
                f"Command failed with exit code {process.returncode}: "
                f"{subprocess.list2cmdline(args)}"
            )
            if _looks_like_memory_failure(process.returncode, details):
                message = f"{_MEMORY_HINT}\n\n{message}"
            raise RuntimeError(f"{message}\n\n{details}" if details else message)


def _looks_like_memory_failure(return_code: int, output: str) -> bool:
    lowered = output.lower()
    return return_code in _ACCESS_VIOLATION_CODES or any(sign in lowered for sign in _MEMORY_SIGNS)


def _start_reader(
    stream: IO[str] | None,
    sink: deque[str],
    on_line: Callable[[str], None] | None,
) -> threading.Thread:
    def read() -> None:
        if stream is None:
            return
        with stream:
            # Universal newlines also split tqdm's carriage-return updates into lines.
            for raw in stream:
                line = raw.rstrip()
                if not line:
                    continue
                sink.append(line)
                if on_line is not None:
                    on_line(line)

    thread = threading.Thread(target=read, daemon=True)
    thread.start()
    return thread


def _stop_process_tree(process: subprocess.Popen[str]) -> None:
    """Stop the command and its children; a venv python.exe on Windows is only a launcher."""
    if process.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            check=False,
            capture_output=True,
        )
    else:
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=10)


def require_executable(name: str) -> None:
    if shutil.which(name) is None:
        raise RuntimeError(f"Required executable not found on PATH: {name}")


class ProPainterAdapter:
    """Adapter for the external ProPainter CLI."""

    def __init__(
        self,
        repo_dir: Path,
        runner: CommandRunner,
        neighbor_length: int,
        ref_stride: int,
        resize_ratio: float,
        fp16: bool,
        python_executable: Path | None = None,
    ) -> None:
        self.repo_dir = repo_dir
        self.runner = runner
        self.neighbor_length = neighbor_length
        self.ref_stride = ref_stride
        self.resize_ratio = resize_ratio
        self.fp16 = fp16
        self.python_executable = python_executable

    @property
    def inference_script(self) -> Path:
        return self.repo_dir / "inference_propainter.py"

    @property
    def resolved_python_executable(self) -> str:
        return str(self.python_executable) if self.python_executable is not None else sys.executable

    def validate(self) -> None:
        if not self.inference_script.exists():
            raise FileNotFoundError(
                f"Could not find ProPainter inference script: {self.inference_script}"
            )
        if self.python_executable is not None and not self.python_executable.is_file():
            raise FileNotFoundError(
                f"Could not find ProPainter Python executable: {self.python_executable}"
            )

    def inpaint(
        self,
        frames_dir: Path,
        masks_dir: Path,
        output_dir: Path,
        on_progress: Callable[[float], None] | None = None,
    ) -> list[Path]:
        """Inpaint a frame sequence and return ProPainter's lossless output frames."""
        self.validate()
        output_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            self.resolved_python_executable,
            str(self.inference_script.resolve()),
            "--video",
            str(frames_dir.resolve()),
            "--mask",
            str(masks_dir.resolve()),
            "--output",
            str(output_dir.resolve()),
            "--save_frames",
            "--neighbor_length",
            str(self.neighbor_length),
            "--ref_stride",
            str(self.ref_stride),
            "--resize_ratio",
            str(self.resize_ratio),
        ]
        if self.fp16:
            cmd.append("--fp16")

        def report(line: str) -> None:
            step = _TQDM_STEP.search(line)
            if step and on_progress is not None and int(step[2]) > 0:
                on_progress(min(1.0, int(step[1]) / int(step[2])))

        self.runner.run(cmd, cwd=self.repo_dir, on_line=report)

        frames = sorted(
            (output_dir / frames_dir.name / "frames").glob("*.png"),
            key=lambda path: int(path.stem),
        )
        expected = sum(1 for _ in frames_dir.glob("*.png"))
        if len(frames) != expected:
            raise RuntimeError(
                f"ProPainter returned {len(frames)} frames, but {expected} were expected."
            )
        return frames


class DiffuEraserAdapter:
    """Refine inpainted frames with DiffuEraser, which paints new detail with a diffusion model."""

    RUNNER = Path(__file__).with_name("diffueraser_runner.py")
    WEIGHTS = ("diffuEraser", "stable-diffusion-v1-5", "sd-vae-ft-mse", "PCM_Weights")

    def __init__(
        self, repo_dir: Path, runner: CommandRunner, python_executable: Path | None = None
    ) -> None:
        self.repo_dir = repo_dir
        self.runner = runner
        self.python_executable = python_executable

    def validate(self) -> None:
        """Raise when DiffuEraser is incomplete, before the slow steps start."""
        if not (self.repo_dir / "diffueraser" / "diffueraser.py").is_file():
            raise FileNotFoundError(f"This is not a DiffuEraser directory: {self.repo_dir}")
        missing = [n for n in self.WEIGHTS if not (self.repo_dir / "weights" / n).is_dir()]
        if missing:
            raise FileNotFoundError(
                f"DiffuEraser weights are missing in {self.repo_dir / 'weights'}: "
                f"{', '.join(missing)}"
            )
        if self.python_executable is not None and not self.python_executable.is_file():
            raise FileNotFoundError(
                f"Could not find DiffuEraser Python executable: {self.python_executable}"
            )

    def refine(
        self, frames_dir: Path, masks_dir: Path, inpainted: Sequence[Path], output_dir: Path
    ) -> list[Path]:
        """Return refined frames in the same number and size as the inpainted ones."""
        priori = output_dir / "priori"
        priori.mkdir(parents=True)
        for index, frame in enumerate(inpainted):
            shutil.copyfile(frame, priori / f"{index:05d}.png")
        folders = {
            "frames": frames_dir,
            "masks": masks_dir,
            "priori": priori,
            "output": output_dir / "frames",
        }
        self.runner.run(
            [
                str(self.python_executable or sys.executable),
                str(self.RUNNER),
                *(part for name, path in folders.items() for part in (f"--{name}", str(path))),
            ],
            cwd=self.repo_dir,
        )
        refined = sorted(folders["output"].glob("*.png"))
        if len(refined) != len(inpainted):
            raise RuntimeError(
                f"DiffuEraser returned {len(refined)} frames, but {len(inpainted)} were expected."
            )
        return refined
