"""Tests for scripts/setup_branch_protection.py. subprocess is always mocked."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "setup_branch_protection.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("setup_branch_protection", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["setup_branch_protection"] = module  # dataclasses look their module up here
    spec.loader.exec_module(module)
    return module


bp = _load()
REPO = "acme/inventory"


def _opts(**kw: Any) -> Any:
    base: dict[str, Any] = {
        "repo": REPO,
        "branch": "main",
        "approvals": 0,
        "enforce_admins": True,
        "dry_run": False,
    }
    base.update(kw)
    return bp.Options(**base)


Responder = Callable[[str, str, Any], tuple[int, str, str]]


class FakeGh:
    """Records every gh call; ``responder(method, path, payload)`` gives (rc, out, err)."""

    def __init__(self, responder: Responder) -> None:
        self.responder = responder
        self.calls: list[tuple[str, str, Any]] = []
        self.argv: list[list[str]] = []

    def __call__(self, argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        self.argv.append(argv)
        assert argv[0] == "gh"
        if argv[1] == "repo":
            return subprocess.CompletedProcess(argv, 0, f"{REPO}\n", "")
        method = argv[argv.index("--method") + 1]
        path = argv[argv.index("--method") + 2]
        payload = json.loads(kw["input"]) if kw.get("input") else None
        self.calls.append((method, path, payload))
        rc, out, err = self.responder(method, path, payload)
        return subprocess.CompletedProcess(argv, rc, out, err)


def ok_responder(existing: list[dict[str, Any]] | None = None) -> Responder:
    def respond(method: str, path: str, payload: Any) -> tuple[int, str, str]:
        if method == "GET":
            return 0, json.dumps(existing or []), ""
        if method == "POST":
            return 0, json.dumps({"id": 42, **payload}), ""
        return 0, json.dumps({"ok": True}), ""

    return respond


def unavailable_responder(status: int) -> Responder:
    def respond(method: str, path: str, payload: Any) -> tuple[int, str, str]:
        if "rulesets" in path:
            msg = "gh: Upgrade to GitHub Pro or make this repository public"
            return 1, "", f"{msg} (HTTP {status})"
        return 0, "{}", ""

    return respond


@pytest.fixture
def fake_gh(monkeypatch: pytest.MonkeyPatch) -> Callable[[Responder], FakeGh]:
    def install(responder: Responder) -> FakeGh:
        fake = FakeGh(responder)
        monkeypatch.setattr(bp.subprocess, "run", fake)
        monkeypatch.setattr(bp.shutil, "which", lambda _: "/usr/bin/gh")
        return fake

    return install


@pytest.fixture
def forbid_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_: Any, **__: Any) -> None:
        pytest.fail("subprocess.run must not be called")

    monkeypatch.setattr(bp.subprocess, "run", boom)


# --- payloads ---------------------------------------------------------------------------


def test_merge_settings_payload() -> None:
    assert bp.merge_settings_payload() == {
        "allow_squash_merge": True,
        "allow_merge_commit": False,
        "allow_rebase_merge": False,
        "allow_auto_merge": True,
        "delete_branch_on_merge": True,
        "squash_merge_commit_title": "PR_TITLE",
        "squash_merge_commit_message": "COMMIT_MESSAGES",
    }


def test_ruleset_payload_defaults() -> None:
    payload = bp.ruleset_payload(_opts())
    assert payload["name"] == "protect-main"
    assert payload["target"] == "branch"
    assert payload["enforcement"] == "active"
    assert payload["bypass_actors"] == []  # admins are bound by the rules
    assert payload["conditions"] == {"ref_name": {"include": ["refs/heads/main"], "exclude": []}}
    rules = {r["type"]: r.get("parameters") for r in payload["rules"]}
    assert set(rules) == {
        "deletion",
        "non_fast_forward",
        "required_linear_history",
        "pull_request",
        "required_status_checks",
    }
    assert rules["deletion"] is None
    assert rules["non_fast_forward"] is None
    assert rules["required_linear_history"] is None
    assert rules["pull_request"] == {
        "required_approving_review_count": 0,
        "dismiss_stale_reviews_on_push": True,
        "require_code_owner_review": False,
        "require_last_push_approval": False,
        "required_review_thread_resolution": True,
        "allowed_merge_methods": ["squash"],
    }
    assert rules["required_status_checks"] == {
        "strict_required_status_checks_policy": True,
        "do_not_enforce_on_create": False,
        "required_status_checks": [{"context": "ci-pass", "integration_id": 15368}],
    }


def test_ruleset_payload_with_approvals_and_admin_bypass() -> None:
    payload = bp.ruleset_payload(_opts(approvals=2, enforce_admins=False, branch="release"))
    assert payload["name"] == "protect-release"
    assert payload["conditions"]["ref_name"]["include"] == ["refs/heads/release"]
    assert payload["bypass_actors"] == [
        {"actor_id": 5, "actor_type": "RepositoryRole", "bypass_mode": "always"}
    ]
    pr = next(r["parameters"] for r in payload["rules"] if r["type"] == "pull_request")
    assert pr["required_approving_review_count"] == 2
    assert pr["require_code_owner_review"] is True


def test_classic_payload_defaults() -> None:
    assert bp.classic_protection_payload(_opts()) == {
        "required_status_checks": {
            "strict": True,
            "checks": [{"context": "ci-pass", "app_id": 15368}],
        },
        "enforce_admins": True,
        "required_pull_request_reviews": {
            "dismiss_stale_reviews": True,
            "require_code_owner_reviews": False,
            "required_approving_review_count": 0,
            "require_last_push_approval": False,
        },
        "restrictions": None,
        "required_linear_history": True,
        "allow_force_pushes": False,
        "allow_deletions": False,
        "required_conversation_resolution": True,
        "block_creations": False,
        "lock_branch": False,
        "allow_fork_syncing": False,
    }


def test_classic_payload_with_approvals_no_admins() -> None:
    payload = bp.classic_protection_payload(_opts(approvals=1, enforce_admins=False))
    assert payload["enforce_admins"] is False
    reviews = payload["required_pull_request_reviews"]
    assert reviews["required_approving_review_count"] == 1
    assert reviews["require_code_owner_reviews"] is True


def test_planned_requests() -> None:
    reqs = bp.planned_requests(_opts())
    assert [(r.method, r.path) for r in reqs] == [
        ("PATCH", f"repos/{REPO}"),
        ("POST", f"repos/{REPO}/rulesets"),
        ("PUT", f"repos/{REPO}/branches/main/protection"),
    ]


# --- argument parsing -------------------------------------------------------------------


def test_parse_defaults() -> None:
    opts = bp.parse_options([])
    assert (opts.repo, opts.branch, opts.approvals, opts.enforce_admins, opts.dry_run) == (
        "",
        "main",
        0,
        True,
        False,
    )


def test_parse_all_flags() -> None:
    opts = bp.parse_options(
        ["--repo", REPO, "--branch", "dev", "--approvals", "3", "--no-enforce-admins", "--dry-run"]
    )
    assert opts == _opts(branch="dev", approvals=3, enforce_admins=False, dry_run=True)


@pytest.mark.parametrize("value", ["-1", "7"])
def test_parse_rejects_bad_approvals(value: str) -> None:
    with pytest.raises(SystemExit) as exc:
        bp.parse_options(["--approvals", value])
    assert exc.value.code == 2


# --- dry run ----------------------------------------------------------------------------


@pytest.mark.usefixtures("forbid_subprocess")
def test_dry_run_prints_payloads_and_calls_nothing(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bp.shutil, "which", lambda _: pytest.fail("which must not be called"))
    assert bp.main(["--dry-run", "--approvals", "1"]) == 0
    out = capsys.readouterr().out
    assert "nothing is sent to GitHub" in out
    assert f"PATCH repos/{bp.DRY_RUN_REPO}\n" in out
    assert f"POST repos/{bp.DRY_RUN_REPO}/rulesets\n" in out
    assert f"PUT repos/{bp.DRY_RUN_REPO}/branches/main/protection\n" in out
    assert '"required_approving_review_count": 1' in out
    assert '"context": "ci-pass"' in out


@pytest.mark.usefixtures("forbid_subprocess")
def test_dry_run_uses_given_repo(capsys: pytest.CaptureFixture[str]) -> None:
    assert bp.main(["--dry-run", "--repo", REPO]) == 0
    assert f"PATCH repos/{REPO}\n" in capsys.readouterr().out


# --- applying ---------------------------------------------------------------------------


def test_apply_creates_ruleset(
    fake_gh: Callable[[Responder], FakeGh], capsys: pytest.CaptureFixture[str]
) -> None:
    fake = fake_gh(ok_responder())
    assert bp.main(["--repo", REPO]) == 0
    assert [(m, p) for m, p, _ in fake.calls] == [
        ("PATCH", f"repos/{REPO}"),
        ("GET", f"repos/{REPO}/rulesets?includes_parents=false"),
        ("POST", f"repos/{REPO}/rulesets"),
    ]
    assert fake.calls[0][2] == bp.merge_settings_payload()
    assert fake.calls[2][2] == bp.ruleset_payload(_opts())
    out = capsys.readouterr().out
    assert "created repository ruleset 'protect-main' (id 42)" in out
    assert "protection method used: repository ruleset" in out
    argv = fake.argv[0]
    assert "X-GitHub-Api-Version: 2022-11-28" in argv
    assert argv[-2:] == ["--input", "-"]


def test_apply_updates_existing_ruleset(fake_gh: Callable[[Responder], FakeGh]) -> None:
    fake = fake_gh(ok_responder([{"id": 7, "name": "other"}, {"id": 9, "name": "protect-main"}]))
    assert bp.main(["--repo", REPO]) == 0
    assert fake.calls[-1][:2] == ("PUT", f"repos/{REPO}/rulesets/9")
    assert fake.calls[-1][2] == bp.ruleset_payload(_opts())


@pytest.mark.parametrize("status", [403, 404])
def test_falls_back_to_classic(
    fake_gh: Callable[[Responder], FakeGh], capsys: pytest.CaptureFixture[str], status: int
) -> None:
    fake = fake_gh(unavailable_responder(status))
    assert bp.main(["--repo", REPO, "--approvals", "1", "--no-enforce-admins"]) == 0
    method, path, payload = fake.calls[-1]
    assert (method, path) == ("PUT", f"repos/{REPO}/branches/main/protection")
    assert payload == bp.classic_protection_payload(_opts(approvals=1, enforce_admins=False))
    out = capsys.readouterr().out
    assert f"rulesets unavailable (HTTP {status})" in out
    assert "protection method used: classic branch protection" in out


def test_other_ruleset_errors_do_not_fall_back(
    fake_gh: Callable[[Responder], FakeGh], capsys: pytest.CaptureFixture[str]
) -> None:
    def respond(method: str, path: str, payload: Any) -> tuple[int, str, str]:
        if method == "POST":
            return 1, "", "gh: Validation Failed (HTTP 422)"
        return 0, "[]" if method == "GET" else "{}", ""

    fake = fake_gh(respond)
    assert bp.main(["--repo", REPO]) == 1
    assert not any("protection" in p for _, p, _ in fake.calls)
    assert "error (HTTP 422)" in capsys.readouterr().err


def test_repo_defaults_to_gh_repo_view(fake_gh: Callable[[Responder], FakeGh]) -> None:
    fake = fake_gh(ok_responder())
    assert bp.main([]) == 0
    assert fake.argv[0] == [
        "gh",
        "repo",
        "view",
        "--json",
        "nameWithOwner",
        "--jq",
        ".nameWithOwner",
    ]
    assert fake.calls[0][1] == f"repos/{REPO}"


def test_gh_error_without_status(
    fake_gh: Callable[[Responder], FakeGh], capsys: pytest.CaptureFixture[str]
) -> None:
    fake_gh(lambda *_: (1, "", ""))
    assert bp.main(["--repo", REPO]) == 1
    assert "gh exited 1" in capsys.readouterr().err


def test_gh_missing(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(bp.shutil, "which", lambda _: None)
    assert bp.main(["--repo", REPO]) == 1
    assert "gh CLI is not on PATH" in capsys.readouterr().err


def test_gh_api_empty_response(fake_gh: Callable[[Responder], FakeGh]) -> None:
    fake_gh(lambda *_: (0, "", ""))
    assert bp.gh_api(bp.Request("PUT", "repos/x/y")) is None


# --- CODEOWNERS warning ------------------------------------------------------------------


def test_codeowners_warning(tmp_path: Path) -> None:
    owners = tmp_path / ".github" / "CODEOWNERS"
    owners.parent.mkdir()
    owners.write_text("* @OWNER_PLACEHOLDER\n", encoding="utf-8")
    assert bp.codeowners_warning(_opts(approvals=0), tmp_path) is None
    warning = bp.codeowners_warning(_opts(approvals=1), tmp_path)
    assert warning is not None
    assert "OWNER_PLACEHOLDER" in warning
    owners.write_text("* @real-owner\n", encoding="utf-8")
    assert bp.codeowners_warning(_opts(approvals=1), tmp_path) is None
    assert bp.codeowners_warning(_opts(approvals=1), tmp_path / "missing") is None


@pytest.mark.usefixtures("forbid_subprocess")
def test_main_prints_codeowners_warning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / ".github").mkdir()
    (tmp_path / ".github" / "CODEOWNERS").write_text("* @OWNER_PLACEHOLDER\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert bp.main(["--dry-run", "--approvals", "1"]) == 0
    assert "warning:" in capsys.readouterr().err
