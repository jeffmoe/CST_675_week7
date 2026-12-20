"""Tests for ``scripts/ci/check_doc_links.py``, the relative-link checker for the docs."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "ci" / "check_doc_links.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_doc_links", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_doc_links"] = module
    spec.loader.exec_module(module)
    return module


cdl = _load()

TRACKED = [
    "README.md",
    "docs/aws.md",
    "docs/design/plan.md",
    "docs/report/figures/a.png",
    "scripts/deprovision.sh",
]
AWS = """# AWS

## Final teardown checklist

## Request and response

### What `deploy-eval` does

## Notes

## Notes
"""


@pytest.mark.parametrize(
    ("heading", "anchor"),
    [
        ("Final teardown checklist", "final-teardown-checklist"),
        ("What `deploy-eval` does", "what-deploy-eval-does"),
        ("CI/CD", "cicd"),
        ("Results (release 1.0.0)", "results-release-100"),
        ("2.4 Allocation and supplier smoothing", "24-allocation-and-supplier-smoothing"),
        ("See [the plan](plan.md)", "see-the-plan"),
    ],
)
def test_slug_matches_github(heading: str, anchor: str) -> None:
    assert cdl.slug(heading) == anchor


def test_anchors_number_repeated_headings_and_skip_code() -> None:
    text = AWS + "```bash\n# not a heading\n```\n"
    found = cdl.anchors(text)
    assert {"notes", "notes-1", "final-teardown-checklist"} <= found
    assert "not-a-heading" not in found


def test_links_finds_inline_images_and_references_but_not_code_or_urls() -> None:
    text = """See [aws](docs/aws.md#final-teardown-checklist) and ![fig](figures/a.png "t").
[ref]: docs/design/plan.md
Not `[code](nowhere.md)`, not [web](https://example.org), [mail](mailto:a@b.c).

```text
[fenced](nowhere.md)
```
[angle](<docs/aws.md>) and [here](#local)
"""
    targets = [link.target for link in cdl.links("README.md", text)]
    assert targets == [
        "docs/aws.md#final-teardown-checklist",
        "figures/a.png",
        "docs/design/plan.md",
        "docs/aws.md",
        "#local",
    ]


@pytest.mark.parametrize(
    ("source", "target", "expected"),
    [
        ("README.md", "docs/aws.md", ("docs/aws.md", "")),
        ("docs/model_card.md", "design/plan.md#x", ("docs/design/plan.md", "x")),
        ("docs/report/README.md", "../aws.md", ("docs/aws.md", "")),
        ("docs/reproduce.md", "../README.md#quickstart", ("README.md", "quickstart")),
        ("docs/aws.md", "#notes", ("docs/aws.md", "notes")),
        ("docs/aws.md", "./design/./plan.md", ("docs/design/plan.md", "")),
        ("docs/aws.md", "/scripts/deprovision.sh", ("scripts/deprovision.sh", "")),
    ],
)
def test_resolve(source: str, target: str, expected: tuple[str, str]) -> None:
    assert cdl.resolve(source, target) == expected


def test_check_accepts_good_links() -> None:
    files = {
        "README.md": "[a](docs/aws.md#final-teardown-checklist) [b](docs/) "
        "[c](scripts/deprovision.sh) [d](docs/aws.md#what-deploy-eval-does)\n",
        "docs/aws.md": AWS + "[up](../README.md) [self](#notes-1) [f](report/figures/a.png)\n",
    }
    assert cdl.check(files, TRACKED) == []


def test_check_reports_missing_targets_and_anchors() -> None:
    files = {
        "README.md": "[brief](docs/design/assignment.md)\n\n[x](docs/aws.md#no-such)\n",
    }
    problems = cdl.check(files, TRACKED, {"docs/aws.md": AWS})
    assert problems == [
        "README.md:1: docs/design/assignment.md: target is not a tracked file or folder",
        "README.md:3: docs/aws.md#no-such: no heading with anchor #no-such",
    ]


def test_an_anchor_into_a_non_markdown_file_is_not_checked() -> None:
    assert cdl.check({"README.md": "[s](scripts/deprovision.sh#L3)\n"}, TRACKED) == []


def test_default_files_are_the_tracked_docs() -> None:
    tracked = [*TRACKED, "CHANGELOG.md", "notebooks/x.md", "docs/a.txt", "CONTRIBUTING.md"]
    assert cdl.default_files(tracked) == [
        "README.md",
        "docs/aws.md",
        "docs/design/plan.md",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
    ]


def test_main_on_the_repository(capsys: pytest.CaptureFixture[str]) -> None:
    assert cdl.main([]) == 0
    assert "doc links OK" in capsys.readouterr().out


def test_main_reports_a_broken_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "doc.md").write_text("[gone](missing.md)\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cdl, "tracked_files", lambda: ["doc.md"])
    assert cdl.main(["doc.md"]) == 1
    assert "doc.md:1: missing.md: target is not a tracked file or folder" in capsys.readouterr().err
