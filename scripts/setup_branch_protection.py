#!/usr/bin/env python3
"""Protect the main branch and set squash-only merging, through the ``gh`` CLI.

Applies to the branch (default ``main``):

* a pull request is required, with ``--approvals`` approving reviews (default 0);
  stale approvals are dismissed on new commits; code-owner review is required when
  ``--approvals`` is 1 or more;
* the ``ci-pass`` status check must pass on a branch that is up to date with main;
* review conversations must be resolved; history must be linear;
* force pushes and branch deletion are blocked;
* admins are bound by the rules unless ``--no-enforce-admins``.

It also sets repository merge options: squash merge only, delete head branches on
merge, allow auto-merge.

A repository ruleset is used when the plan supports it. If GitHub answers 403 or 404
(rulesets unavailable, e.g. a private repo on the Free plan), it falls back to classic
branch protection. The script prints which one it used. ``--dry-run`` prints every
request (method, path, JSON payload) and calls nothing.

Requires ``gh`` authenticated as a repository admin (``gh auth login``).

Usage::

    python scripts/setup_branch_protection.py --dry-run
    python scripts/setup_branch_protection.py --repo owner/name --approvals 1
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess  # nosec B404 - argv lists only, never a shell
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_CHECK = "ci-pass"
GITHUB_ACTIONS_APP_ID = 15368
"""App id of GitHub Actions: only an Actions run can satisfy the required check."""
REPO_ADMIN_ROLE_ID = 5
"""Built-in repository role id for Admin, used as a ruleset bypass actor."""
MAX_APPROVALS = 6
DRY_RUN_REPO = "OWNER/REPO"
CODEOWNERS_PATH = Path(".github") / "CODEOWNERS"
CODEOWNERS_PLACEHOLDER = "OWNER_PLACEHOLDER"
FALLBACK_STATUSES = frozenset({403, 404})
API_HEADERS = ("Accept: application/vnd.github+json", "X-GitHub-Api-Version: 2022-11-28")

Payload = dict[str, Any]


class GhError(RuntimeError):
    """A failed ``gh`` invocation, with the HTTP status when GitHub returned one."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Options:
    """Validated command-line options."""

    repo: str
    branch: str
    approvals: int
    enforce_admins: bool
    dry_run: bool

    @property
    def ruleset_name(self) -> str:
        """Name of the ruleset this script owns; it is updated in place on re-runs."""
        return f"protect-{self.branch}"

    @property
    def require_code_owner_review(self) -> bool:
        """Code-owner review is only meaningful when at least one approval is required."""
        return self.approvals >= 1


@dataclass(frozen=True)
class Request:
    """One GitHub REST call."""

    method: str
    path: str
    payload: Payload | None = None


# --- payloads -------------------------------------------------------------------------


def merge_settings_payload() -> Payload:
    """Repository merge options: squash only, delete head branches, allow auto-merge."""
    return {
        "allow_squash_merge": True,
        "allow_merge_commit": False,
        "allow_rebase_merge": False,
        "allow_auto_merge": True,
        "delete_branch_on_merge": True,
        "squash_merge_commit_title": "PR_TITLE",
        "squash_merge_commit_message": "COMMIT_MESSAGES",
    }


def ruleset_payload(opts: Options) -> Payload:
    """Repository ruleset for ``opts.branch``."""
    bypass: list[Payload] = (
        []
        if opts.enforce_admins
        else [
            {
                "actor_id": REPO_ADMIN_ROLE_ID,
                "actor_type": "RepositoryRole",
                "bypass_mode": "always",
            }
        ]
    )
    return {
        "name": opts.ruleset_name,
        "target": "branch",
        "enforcement": "active",
        "bypass_actors": bypass,
        "conditions": {"ref_name": {"include": [f"refs/heads/{opts.branch}"], "exclude": []}},
        "rules": [
            {"type": "deletion"},
            {"type": "non_fast_forward"},
            {"type": "required_linear_history"},
            {
                "type": "pull_request",
                "parameters": {
                    "required_approving_review_count": opts.approvals,
                    "dismiss_stale_reviews_on_push": True,
                    "require_code_owner_review": opts.require_code_owner_review,
                    "require_last_push_approval": False,
                    "required_review_thread_resolution": True,
                    "allowed_merge_methods": ["squash"],
                },
            },
            {
                "type": "required_status_checks",
                "parameters": {
                    "strict_required_status_checks_policy": True,
                    "do_not_enforce_on_create": False,
                    "required_status_checks": [
                        {"context": REQUIRED_CHECK, "integration_id": GITHUB_ACTIONS_APP_ID}
                    ],
                },
            },
        ],
    }


def classic_protection_payload(opts: Options) -> Payload:
    """Classic branch protection for ``opts.branch`` (fallback when rulesets are unavailable)."""
    return {
        "required_status_checks": {
            "strict": True,
            "checks": [{"context": REQUIRED_CHECK, "app_id": GITHUB_ACTIONS_APP_ID}],
        },
        "enforce_admins": opts.enforce_admins,
        "required_pull_request_reviews": {
            "dismiss_stale_reviews": True,
            "require_code_owner_reviews": opts.require_code_owner_review,
            "required_approving_review_count": opts.approvals,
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


def planned_requests(opts: Options) -> list[Request]:
    """Every write request the script may make, in order (shown by ``--dry-run``)."""
    return [
        Request("PATCH", f"repos/{opts.repo}", merge_settings_payload()),
        Request("POST", f"repos/{opts.repo}/rulesets", ruleset_payload(opts)),
        Request(
            "PUT",
            f"repos/{opts.repo}/branches/{opts.branch}/protection",
            classic_protection_payload(opts),
        ),
    ]


# --- gh plumbing ----------------------------------------------------------------------

_HTTP_STATUS_RE = re.compile(r"\(HTTP (\d{3})\)")


def run_gh(args: Sequence[str], stdin: str | None = None) -> str:
    """Run ``gh`` with ``args`` and return stdout.

    Raises:
        GhError: On a non-zero exit, with the HTTP status parsed from stderr if present.
    """
    result = subprocess.run(  # noqa: S603  # nosec B603 B607 - fixed gh argv, no shell
        ["gh", *args],  # noqa: S607 - gh is resolved from PATH on purpose
        input=stdin,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if result.returncode != 0:
        stderr = result.stderr.strip()
        match = _HTTP_STATUS_RE.search(stderr)
        status = int(match.group(1)) if match else None
        raise GhError(stderr or f"gh exited {result.returncode}", status)
    return result.stdout


def gh_api(request: Request) -> Any:
    """Send one REST request through ``gh api`` and return the decoded JSON (or None)."""
    args = ["api", "--method", request.method, request.path]
    for header in API_HEADERS:
        args += ["-H", header]
    stdin = None
    if request.payload is not None:
        args += ["--input", "-"]
        stdin = json.dumps(request.payload)
    out = run_gh(args, stdin)
    return json.loads(out) if out.strip() else None


def default_repo() -> str:
    """``owner/name`` of the repository ``gh`` resolves from the current directory."""
    return run_gh(["repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"]).strip()


# --- actions --------------------------------------------------------------------------


def apply_ruleset(opts: Options) -> str:
    """Create or update this script's ruleset; return a description of what was done."""
    existing = gh_api(Request("GET", f"repos/{opts.repo}/rulesets?includes_parents=false"))
    match = next(
        (r for r in existing or [] if r.get("name") == opts.ruleset_name and "id" in r), None
    )
    payload = ruleset_payload(opts)
    if match is None:
        created = gh_api(Request("POST", f"repos/{opts.repo}/rulesets", payload))
        return f"created repository ruleset '{opts.ruleset_name}' (id {created['id']})"
    gh_api(Request("PUT", f"repos/{opts.repo}/rulesets/{match['id']}", payload))
    return f"updated repository ruleset '{opts.ruleset_name}' (id {match['id']})"


def apply_classic(opts: Options) -> str:
    """Set classic branch protection; return a description of what was done."""
    path = f"repos/{opts.repo}/branches/{opts.branch}/protection"
    gh_api(Request("PUT", path, classic_protection_payload(opts)))
    return f"applied classic branch protection to '{opts.branch}'"


def apply(opts: Options) -> str:
    """Apply merge settings, then a ruleset or, failing that, classic protection."""
    gh_api(Request("PATCH", f"repos/{opts.repo}", merge_settings_payload()))
    print(f"{opts.repo}: merge settings applied (squash only, delete branch, auto-merge)")
    try:
        done = apply_ruleset(opts)
        method = "repository ruleset"
    except GhError as exc:
        if exc.status not in FALLBACK_STATUSES:
            raise
        print(f"rulesets unavailable (HTTP {exc.status}); falling back to classic protection")
        done = apply_classic(opts)
        method = "classic branch protection"
    print(f"{opts.repo}: {done}")
    print(f"protection method used: {method}")
    return method


def print_dry_run(opts: Options) -> None:
    """Print every request with its payload without calling anything."""
    print(f"dry run for {opts.repo} branch '{opts.branch}': nothing is sent to GitHub")
    notes = {
        "POST": "ruleset (preferred; PUT to rulesets/<id> instead if it already exists)",
        "PUT": "classic branch protection (only if rulesets return HTTP 403/404)",
        "PATCH": "repository merge settings",
    }
    for request in planned_requests(opts):
        print(f"\n# {notes[request.method]}\n{request.method} {request.path}")
        print(json.dumps(request.payload, indent=2))


def codeowners_warning(opts: Options, root: Path = Path()) -> str | None:
    """Warn when code-owner review is required but CODEOWNERS still has the placeholder."""
    path = root / CODEOWNERS_PATH
    if not opts.require_code_owner_review or not path.is_file():
        return None
    if CODEOWNERS_PLACEHOLDER in path.read_text(encoding="utf-8"):
        return (
            f"warning: {path} still names @{CODEOWNERS_PLACEHOLDER}; with code-owner review "
            "required, no PR can be merged until it names a real owner"
        )
    return None


# --- CLI ------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(
        description="Protect a branch and set squash-only merging via the gh CLI."
    )
    parser.add_argument("--repo", default=None, help="owner/name (default: gh repo view)")
    parser.add_argument("--branch", default="main", help="branch to protect (default: main)")
    parser.add_argument(
        "--approvals",
        type=int,
        default=0,
        help=f"required approving reviews, 0-{MAX_APPROVALS} (default: 0)",
    )
    parser.add_argument(
        "--enforce-admins",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="apply the rules to admins too (default: on)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the JSON payloads and call nothing"
    )
    return parser


def parse_options(argv: Sequence[str] | None = None) -> Options:
    """Parse and validate arguments; the repo is resolved later if not given."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0 <= args.approvals <= MAX_APPROVALS:
        parser.error(f"--approvals must be between 0 and {MAX_APPROVALS}")
    return Options(
        repo=args.repo or "",
        branch=args.branch,
        approvals=args.approvals,
        enforce_admins=args.enforce_admins,
        dry_run=args.dry_run,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the script; return 0 on success, 1 on a GitHub or gh error."""
    opts = parse_options(argv)
    warning = codeowners_warning(opts)
    if warning:
        print(warning, file=sys.stderr)
    if opts.dry_run:
        print_dry_run(opts if opts.repo else _with_repo(opts, DRY_RUN_REPO))
        return 0
    if shutil.which("gh") is None:
        print("error: the gh CLI is not on PATH (https://cli.github.com)", file=sys.stderr)
        return 1
    try:
        if not opts.repo:
            opts = _with_repo(opts, default_repo())
        apply(opts)
    except GhError as exc:
        status = f" (HTTP {exc.status})" if exc.status else ""
        print(f"error{status}: {exc}", file=sys.stderr)
        return 1
    return 0


def _with_repo(opts: Options, repo: str) -> Options:
    return Options(repo, opts.branch, opts.approvals, opts.enforce_admins, opts.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
