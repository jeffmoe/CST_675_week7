"""Tests for scripts/ci/changelog_section.py."""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "changelog_section.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("changelog_section", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cl = _load()

CHANGELOG = """# Changelog

Intro text.

## [Unreleased]

### Added

- Work in progress.

## [0.2.0] - 2027-01-10

### Fixed

- A bug.

## [0.1.0] - 2026-12-20

### Added

- First release.

## [0.0.1] - 2026-12-01

[0.2.0]: https://example.com/compare/v0.1.0...v0.2.0
[0.1.0]: https://example.com/releases/v0.1.0
"""


def test_extract_middle_section() -> None:
    assert cl.extract_section(CHANGELOG, "0.2.0") == "### Fixed\n\n- A bug."


def test_extract_accepts_v_prefix() -> None:
    assert cl.extract_section(CHANGELOG, "v0.1.0") == "### Added\n\n- First release."


def test_extract_unreleased() -> None:
    assert cl.extract_section(CHANGELOG, "Unreleased") == "### Added\n\n- Work in progress."


def test_last_section_drops_link_references() -> None:
    assert cl.extract_section(CHANGELOG, "0.0.1") == ""


def test_missing_version() -> None:
    assert cl.extract_section(CHANGELOG, "9.9.9") is None


def test_main_writes_output(tmp_path: Path) -> None:
    src = tmp_path / "CHANGELOG.md"
    src.write_text(CHANGELOG, encoding="utf-8")
    out = tmp_path / "notes.md"
    assert cl.main(["v0.1.0", "--changelog", str(src), "-o", str(out)]) == 0
    assert out.read_text(encoding="utf-8") == "### Added\n\n- First release.\n"


def test_main_stdout(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "CHANGELOG.md"
    src.write_text(CHANGELOG, encoding="utf-8")
    assert cl.main(["0.2.0", "--changelog", str(src)]) == 0
    assert capsys.readouterr().out == "### Fixed\n\n- A bug.\n"


@pytest.mark.parametrize("version", ["9.9.9", "0.0.1"])
def test_main_missing_or_empty_fails(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], version: str
) -> None:
    src = tmp_path / "CHANGELOG.md"
    src.write_text(CHANGELOG, encoding="utf-8")
    assert cl.main([version, "--changelog", str(src)]) == 1
    assert "no non-empty" in capsys.readouterr().err


def test_repo_changelog_has_a_section_for_the_package_version() -> None:
    root = SCRIPT.parents[2]
    text = (root / "CHANGELOG.md").read_text(encoding="utf-8")
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    found = re.search(r'^version = "([^"]+)"$', pyproject, re.M)
    assert found is not None
    version = found[1]
    assert "## [Unreleased]" in text
    assert cl.extract_section(text, version)
    assert re.search(rf"^## \[{re.escape(version)}\] - \d{{4}}-\d{{2}}-\d{{2}}$", text, re.M)
