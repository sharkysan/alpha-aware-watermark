from pathlib import Path

import pytest

from watermark_remover.settings import EnvDefaults, load_env_defaults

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
