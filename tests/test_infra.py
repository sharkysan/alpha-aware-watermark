import sys
from pathlib import Path

import pytest

from watermark_remover.infra import ProPainterAdapter, SubprocessCommandRunner


class FakeProPainter:
    """Stands in for the ProPainter process: writes one output frame per input frame."""

    def __init__(self, missing: int = 0):
        self.calls = []
        self.missing = missing

    def run(self, args, cwd=None, on_line=None):
        self.calls.append((args, cwd))
        frames = Path(args[args.index("--video") + 1])
        output = Path(args[args.index("--output") + 1]) / frames.name / "frames"
        output.mkdir(parents=True)
        for index in range(len(list(frames.glob("*.png"))) - self.missing):
            (output / f"{index:04d}.png").write_bytes(b"png")
        if on_line is not None:
            on_line(" 50%|#####     | 6/12 [00:03<00:03,  1.9it/s]")
            on_line("Pretrained flow completion model has loaded...")


def _repo(tmp_path: Path) -> Path:
    repo = tmp_path / "ProPainter"
    repo.mkdir()
    (repo / "inference_propainter.py").write_text("# stub", encoding="utf-8")
    return repo


def _adapter(repo: Path, runner, **overrides) -> ProPainterAdapter:
    values = {"neighbor_length": 6, "ref_stride": 14, "resize_ratio": 0.75, "fp16": True}
    values.update(overrides)
    return ProPainterAdapter(repo_dir=repo, runner=runner, **values)


def _sequence(tmp_path: Path, count: int) -> tuple[Path, Path]:
    frames, masks = tmp_path / "frames", tmp_path / "masks"
    for folder in (frames, masks):
        folder.mkdir()
        for index in range(count):
            (folder / f"{index:05d}.png").write_bytes(b"png")
    return frames, masks


def test_propainter_writes_lossless_frames_to_our_own_directory(tmp_path: Path):
    repo = _repo(tmp_path)
    runner = FakeProPainter()
    frames, masks = _sequence(tmp_path, 3)
    progress: list[float] = []

    result = _adapter(repo, runner).inpaint(frames, masks, tmp_path / "out", progress.append)

    command, cwd = runner.calls[0]
    assert cwd == repo
    assert "--save_frames" in command
    assert "--fp16" in command
    assert command[command.index("--output") + 1] == str((tmp_path / "out").resolve())
    assert command[command.index("--resize_ratio") + 1] == "0.75"
    assert [path.stem for path in result] == ["0000", "0001", "0002"]
    assert progress == [0.5]


def test_propainter_rejects_an_incomplete_result(tmp_path: Path):
    frames, masks = _sequence(tmp_path, 3)
    adapter = _adapter(_repo(tmp_path), FakeProPainter(missing=1))
    with pytest.raises(RuntimeError, match="returned 2 frames, but 3"):
        adapter.inpaint(frames, masks, tmp_path / "out")


def test_propainter_uses_selected_python(tmp_path: Path):
    python = tmp_path / "env" / "python.exe"
    python.parent.mkdir()
    python.write_bytes(b"python")
    adapter = _adapter(_repo(tmp_path), FakeProPainter(), python_executable=python)
    adapter.validate()
    assert adapter.resolved_python_executable == str(python)


def test_subprocess_runner_surfaces_stderr() -> None:
    script = "import sys; sys.stderr.write(\"Unrecognized option 'vsync'.\"); sys.exit(8)"
    with pytest.raises(RuntimeError) as exc_info:
        SubprocessCommandRunner().run([sys.executable, "-c", script])
    message = str(exc_info.value)
    assert "exit code 8" in message
    assert "Unrecognized option 'vsync'." in message


def test_subprocess_runner_streams_carriage_return_progress() -> None:
    script = "import sys; sys.stderr.write('step 1\\rstep 2\\rstep 3\\n')"
    lines: list[str] = []
    SubprocessCommandRunner().run([sys.executable, "-c", script], on_line=lines.append)
    assert lines == ["step 1", "step 2", "step 3"]


@pytest.mark.parametrize(
    "script",
    [
        "import sys; sys.stderr.write('torch.OutOfMemoryError: CUDA out of memory.'); sys.exit(1)",
        "import os; os._exit(-1073741819)",
    ],
)
def test_memory_failures_are_explained(script: str) -> None:
    if "-1073741819" in script and sys.platform != "win32":
        pytest.skip("access violations are reported this way on Windows only")
    with pytest.raises(RuntimeError, match="ran out of memory. Close other programs"):
        SubprocessCommandRunner().run([sys.executable, "-c", script])


def test_other_failures_do_not_blame_memory() -> None:
    with pytest.raises(RuntimeError) as exc_info:
        SubprocessCommandRunner().run([sys.executable, "-c", "raise SystemExit(3)"])
    assert "memory" not in str(exc_info.value)
