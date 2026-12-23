from pathlib import Path

import pytest

from watermark_remover.settings import (
    DIR_ENV_VAR,
    PYTHON_ENV_VAR,
    EnvDefaults,
    load_env_defaults,
    save_env_values,
)

DIR_KEY = "WATERMARK_PROPAINTER_DIR"
PYTHON_KEY = "WATERMARK_PROPAINTER_PYTHON"
WINDOWS_DIR = r"C:\Work\ProPainter"
WINDOWS_PYTHON = r"C:\Users\user\miniconda3\envs\propainter\python.exe"
FROM_FILE = r"C:\FromFile"


@pytest.fixture(autouse=True)
def _clear_process_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(DIR_KEY, raising=False)
    monkeypatch.delenv(PYTHON_KEY, raising=False)


def test_missing_env_file_yields_empty_defaults(tmp_path: Path) -> None:
    assert load_env_defaults(tmp_path / "absent.env") == EnvDefaults("", "")


def test_reads_both_propainter_paths(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"{DIR_KEY}={WINDOWS_DIR}\n{PYTHON_KEY}={WINDOWS_PYTHON}\n",
        encoding="utf-8",
    )
    defaults = load_env_defaults(env_file)
    assert defaults.propainter_dir == WINDOWS_DIR
    assert defaults.propainter_python == WINDOWS_PYTHON


def test_quoted_windows_path_keeps_backslashes(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f'{PYTHON_KEY}="{WINDOWS_PYTHON}"\n', encoding="utf-8")
    assert load_env_defaults(env_file).propainter_python == WINDOWS_PYTHON


def test_ignores_comments_blank_lines_and_malformed_entries(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"# a comment\n\n   \nNOT_A_PAIR\n   {DIR_KEY}={WINDOWS_DIR}   \n",
        encoding="utf-8",
    )
    assert load_env_defaults(env_file).propainter_dir == WINDOWS_DIR


def test_tolerates_export_prefix(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"export {DIR_KEY}=/opt/propainter\n", encoding="utf-8")
    assert load_env_defaults(env_file).propainter_dir == "/opt/propainter"


def test_process_environment_overrides_the_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(f"{DIR_KEY}={FROM_FILE}\n", encoding="utf-8")
    monkeypatch.setenv(DIR_KEY, r"C:\FromShell")
    assert load_env_defaults(env_file).propainter_dir == r"C:\FromShell"


def test_unrelated_keys_are_ignored(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("SOME_OTHER_TOOL=value\n", encoding="utf-8")
    assert load_env_defaults(env_file) == EnvDefaults("", "")


def test_saved_paths_are_read_again_and_other_lines_stay(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text(
        "# My notes\nOTHER=1\nexport WATERMARK_PROPAINTER_PYTHON=C:\\old\\python.exe\n"
        "WATERMARK_PROPAINTER_PYTHON=duplicate\n",
        encoding="utf-8",
    )
    values = {DIR_ENV_VAR: r"C:\Work\ProPainter", PYTHON_ENV_VAR: r"C:\new env\python.exe"}
    assert save_env_values(values, env) == env
    assert env.read_text(encoding="utf-8").splitlines() == [
        "# My notes",
        "OTHER=1",
        r"WATERMARK_PROPAINTER_PYTHON=C:\new env\python.exe",
        r"WATERMARK_PROPAINTER_DIR=C:\Work\ProPainter",
    ]
    stored = load_env_defaults(env)
    assert stored.propainter_dir == values[DIR_ENV_VAR]
    assert stored.propainter_python == values[PYTHON_ENV_VAR]
    assert [path.name for path in tmp_path.iterdir()] == [".env"]


def test_a_new_file_is_created_and_line_breaks_are_refused(tmp_path: Path) -> None:
    save_env_values({DIR_ENV_VAR: "ProPainter"}, tmp_path / ".env")
    assert load_env_defaults(tmp_path / ".env").propainter_dir == "ProPainter"
    with pytest.raises(ValueError, match="line break"):
        save_env_values({DIR_ENV_VAR: "a\nOTHER=2"}, tmp_path / ".env")


def test_diffueraser_paths_are_optional(tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("WATERMARK_DIFFUERASER_DIR=D:\\DiffuEraser\n", encoding="utf-8")
    stored = load_env_defaults(env)
    assert (stored.diffueraser_dir, stored.diffueraser_python) == ("D:\\DiffuEraser", "")
