import re
from pathlib import Path

import watermark_remover

ROOT = Path(__file__).parent.parent


def test_version_is_the_same_everywhere() -> None:
    version = watermark_remover.__version__
    project = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^version = "(.+)"$', project, re.MULTILINE)[1] == version
    assert f"badge/version-{version}-" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert (ROOT / f"RELEASE_NOTES_{version}.md").is_file()
