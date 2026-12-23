from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DIR_ENV_VAR = "WATERMARK_PROPAINTER_DIR"
PYTHON_ENV_VAR = "WATERMARK_PROPAINTER_PYTHON"
DIFFUERASER_DIR_ENV_VAR = "WATERMARK_DIFFUERASER_DIR"
DIFFUERASER_PYTHON_ENV_VAR = "WATERMARK_DIFFUERASER_PYTHON"
# Anchored to the project, not the working directory: the file names a program we execute.
DEFAULT_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


@dataclass(frozen=True)
class EnvDefaults:
    """Path defaults used to pre-fill the UI after a restart."""

    propainter_dir: str = ""
    propainter_python: str = ""
    diffueraser_dir: str = ""
    diffueraser_python: str = ""


def load_env_defaults(env_path: Path | None = None) -> EnvDefaults:
    """Read the paths, letting real environment variables win over the file."""
    file_values = _read_env_file(DEFAULT_ENV_FILE if env_path is None else env_path)
    return EnvDefaults(
        propainter_dir=_lookup(DIR_ENV_VAR, file_values),
        propainter_python=_lookup(PYTHON_ENV_VAR, file_values),
        diffueraser_dir=_lookup(DIFFUERASER_DIR_ENV_VAR, file_values),
        diffueraser_python=_lookup(DIFFUERASER_PYTHON_ENV_VAR, file_values),
    )


def _lookup(name: str, file_values: dict[str, str]) -> str:
    return os.environ.get(name) or file_values.get(name, "")


def _read_env_file(path: Path) -> dict[str, str]:
    """Parse KEY=VALUE lines. Values are literal, so Windows paths need no escaping."""
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}

    values: dict[str, str] = {}
    for line in text.splitlines():
        entry = line.strip()
        if not entry or entry.startswith("#"):
            continue
        if entry.startswith("export "):
            entry = entry[len("export ") :].lstrip()
        key, separator, value = entry.partition("=")
        if not separator:
            continue
        values[key.strip()] = _unquote(value.strip())
    return values


def _unquote(value: str) -> str:
    """Strip one layer of matching quotes without touching the characters inside."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1]
    return value


def save_env_values(values: dict[str, str], env_path: Path | None = None) -> Path:
    """Store settings in the .env file and keep every other line of it."""
    path = DEFAULT_ENV_FILE if env_path is None else env_path
    for value in values.values():
        if len(value.splitlines()) > 1:
            raise ValueError("A path cannot contain a line break")
    lines = path.read_text(encoding="utf-8-sig").splitlines() if path.exists() else []
    pending = dict(values)
    result: list[str] = []
    for line in lines:
        name = line.strip().removeprefix("export ").partition("=")[0].strip()
        if "=" not in line or name not in values:
            result.append(line)
        elif name in pending:
            result.append(f"{name}={pending.pop(name)}")
    result += [f"{name}={value}" for name, value in pending.items()]
    # Replace the file in one step, so a crash cannot leave half of it.
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text("\n".join(result) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path
