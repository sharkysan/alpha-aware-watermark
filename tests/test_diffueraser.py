"""The optional DiffuEraser step, without its models."""

import shutil
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import pytest

from watermark_remover.diffueraser_runner import WINDOW, pad_indices, work_size
from watermark_remover.infra import DiffuEraserAdapter


def _installation(folder: Path) -> Path:
    (folder / "diffueraser").mkdir(parents=True)
    (folder / "diffueraser" / "diffueraser.py").write_text("", encoding="utf-8")
    for name in DiffuEraserAdapter.WEIGHTS:
        (folder / "weights" / name).mkdir(parents=True)
    return folder


class Runner:
    """Brightens the inpainted frames instead of running a diffusion model."""

    def __init__(self, lost: int = 0) -> None:
        self.lost = lost
        self.calls: list[list[str]] = []

    def run(self, args, cwd=None, on_line=None) -> None:
        self.calls.append(args)
        folders = {name[2:]: Path(value) for name, value in zip(args[2::2], args[3::2], strict=True)}
        folders["output"].mkdir()
        frames = sorted(folders["priori"].glob("*.png"))
        for frame in frames[: len(frames) - self.lost]:
            cv2.imwrite(str(folders["output"] / frame.name), cv2.imread(str(frame)) + 10)


def _frames(folder: Path, count: int) -> list[Path]:
    folder.mkdir()
    paths = [folder / f"{index:04d}.png" for index in range(count)]
    for path in paths:
        cv2.imwrite(str(path), np.full((8, 8, 3), 100, np.uint8))
    return paths


def test_refined_frames_replace_the_inpainted_ones(tmp_path: Path) -> None:
    runner = Runner()
    adapter = DiffuEraserAdapter(_installation(tmp_path / "repo"), runner, Path("env/python.exe"))
    inpainted = _frames(tmp_path / "inpainted", 3)
    result = adapter.refine(tmp_path / "f", tmp_path / "m", inpainted, tmp_path / "refined")
    assert [int(cv2.imread(str(path)).mean()) for path in result] == [110] * 3
    assert runner.calls[0][0] == str(Path("env/python.exe"))
    assert Path(runner.calls[0][1]).name == "diffueraser_runner.py"


def test_missing_frames_are_noticed(tmp_path: Path) -> None:
    adapter = DiffuEraserAdapter(_installation(tmp_path / "repo"), Runner(lost=1))
    with pytest.raises(RuntimeError, match="returned 2 frames, but 3"):
        adapter.refine(tmp_path, tmp_path, _frames(tmp_path / "i", 3), tmp_path / "refined")


def test_incomplete_installation_is_explained(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not a DiffuEraser directory"):
        DiffuEraserAdapter(tmp_path, Runner()).validate()
    repo = _installation(tmp_path / "repo")
    DiffuEraserAdapter(repo, Runner()).validate()
    shutil.rmtree(repo / "weights" / "PCM_Weights")
    with pytest.raises(FileNotFoundError, match="PCM_Weights"):
        DiffuEraserAdapter(repo, Runner()).validate()


@pytest.mark.parametrize("count", [1, 2, 5, 21])
def test_short_clips_swing_back_and_forth(count: int) -> None:
    order = pad_indices(count)
    assert len(order) == WINDOW and order[:count] == list(range(count))
    assert all(abs(a - b) <= 1 for a, b in pairwise(order))


def test_long_clips_stay_as_they_are() -> None:
    assert pad_indices(40) == list(range(40))


@pytest.mark.parametrize(
    ("size", "expected"), [((260, 214), (512, 424)), ((600, 200), (600, 200)), ((971, 333), (968, 336))]
)
def test_small_areas_are_enlarged_to_the_training_size(size, expected) -> None:
    assert work_size(*size) == expected
