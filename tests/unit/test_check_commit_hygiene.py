"""Tests for scripts/ci/check_commit_hygiene.py."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "ci" / "check_commit_hygiene.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_commit_hygiene", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_commit_hygiene"] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


hygiene = _load()
FS, RS = hygiene.FIELD_SEP, hygiene.RECORD_SEP


def _log(*commits: tuple[str, str]) -> str:
    """Build git log output in the script's --format."""
    return "".join(f"{sha}{FS}{msg}{RS}\n" for sha, msg in commits)


class FakeRun:
    """Stand-in for subprocess.run that records argv and returns a fixed result."""

    def __init__(self, stdout: str = "", returncode: int = 0, stderr: str = "") -> None:
        self.result = subprocess.CompletedProcess([], returncode, stdout, stderr)
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        return self.result


@pytest.fixture(autouse=True)
def _no_pr_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PR_TITLE", raising=False)
    monkeypatch.delenv("PR_BODY", raising=False)


# --- parsing ----------------------------------------------------------------------------


def test_parse_log_keeps_full_messages_and_trailers() -> None:
    out = _log(
        ("a" * 40, "feat: one\n\nBody line\n\nRefs: #1\n"),
        ("b" * 40, "fix: two\n"),
    )
    commits = hygiene.parse_log(out)
    assert [c.sha for c in commits] == ["a" * 40, "b" * 40]
    assert "Refs: #1" in commits[0].message
    assert commits[1].message.startswith("fix: two")


def test_parse_log_empty() -> None:
    assert hygiene.parse_log("") == []
    assert hygiene.parse_log("\n\n") == []


# --- detection --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "feat: x\n\nCo-authored-by: Someone <s@example.com>",
        "feat: x\n\n\N{ROBOT FACE} Generated with [Claude Code](https://claude.com)",
        "feat: x\n\nCreated by ChatGPT",
        # Unlike the commit-msg hook, '#' lines are final text here, not git comments.
        "feat: x\n\n# Generated with Copilot",
    ],
)
def test_check_flags_commits(message: str) -> None:
    findings = hygiene.check([hygiene.Commit("c" * 40, message)], None, None)
    assert findings
    assert findings[0].where == "commit cccccccccccc"


def test_check_clean_commits_title_and_body() -> None:
    commits = [hygiene.Commit("d" * 40, "chore(ci): add workflow\n\nLock generated with uv.")]
    body = "## Summary\n\nAdds CI.\n\n## Test evidence\n\n```text\nok\n```"
    assert hygiene.check(commits, "ci: add GitHub Actions", body) == []


def test_check_flags_pr_title_and_body() -> None:
    findings = hygiene.check(
        [],
        "feat: thing (generated with Cursor)",
        "## Summary\n\nStuff\n\n\N{ROBOT FACE} Generated with Claude Code",
    )
    assert {f.where for f in findings} == {"PR title", "PR body"}


def test_check_reports_every_bad_commit() -> None:
    commits = [
        hygiene.Commit("1" * 40, "feat: a\n\nCo-Authored-By: A <a@b.c>"),
        hygiene.Commit("2" * 40, "feat: b"),
        hygiene.Commit("3" * 40, "feat: c\n\nGenerated with Gemini"),
    ]
    findings = hygiene.check(commits, None, None)
    assert [f.where for f in findings] == ["commit 111111111111", "commit 333333333333"]


# --- git invocation ---------------------------------------------------------------------


def test_list_commits_argv(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeRun(_log(("e" * 40, "feat: ok\n")))
    monkeypatch.setattr(hygiene.subprocess, "run", fake)
    commits = hygiene.list_commits("origin/main", "HEAD")
    assert len(commits) == 1
    argv = fake.calls[0]
    assert argv[:3] == ["git", "log", "--reverse"]
    assert argv[-1] == "origin/main..HEAD"
    assert any(a.startswith("--format=%H") and "%B" in a for a in argv)


def test_list_commits_git_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hygiene.subprocess, "run", FakeRun(returncode=128, stderr="bad ref"))
    with pytest.raises(RuntimeError, match="bad ref"):
        hygiene.list_commits("nope", "HEAD")


def test_list_commits_real_git_empty_range() -> None:
    # Read-only: HEAD..HEAD is always empty, and works in shallow CI checkouts.
    assert hygiene.list_commits("HEAD", "HEAD") == []


# --- main -------------------------------------------------------------------------------


def test_main_clean(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(hygiene.subprocess, "run", FakeRun(_log(("f" * 40, "fix: ok"))))
    monkeypatch.setenv("PR_TITLE", "fix: ok")
    monkeypatch.setenv("PR_BODY", "## Summary\nfine")
    assert hygiene.main(["--base", "main"]) == 0
    out = capsys.readouterr().out
    assert "1 commit(s), PR title, PR body" in out
    assert "main..HEAD" in out


def test_main_findings_from_env(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(hygiene.subprocess, "run", FakeRun(""))
    monkeypatch.setenv("PR_BODY", "Body\n\nGenerated with Claude Code")
    assert hygiene.main(["--base", "a", "--head", "b"]) == 1
    captured = capsys.readouterr()
    assert "::error::PR body:" in captured.out
    assert "1 problem(s)" in captured.err


def test_main_args_override_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hygiene.subprocess, "run", FakeRun(""))
    monkeypatch.setenv("PR_TITLE", "feat: x (Created with Copilot)")
    assert hygiene.main(["--base", "a", "--title", "feat: clean"]) == 0


def test_main_git_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(hygiene.subprocess, "run", FakeRun(returncode=128, stderr="unknown"))
    assert hygiene.main(["--base", "missing"]) == 2
    assert "unknown" in capsys.readouterr().err
