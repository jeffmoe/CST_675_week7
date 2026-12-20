#!/usr/bin/env python3
"""CI check: reject AI attribution in a pull request's commits, title and body.

Scans every commit in ``BASE..HEAD`` (full message, trailers included) and, when
given, the PR title and body. It uses the same patterns as the commit-msg hook
``scripts/hooks/reject_ai_trailers.py``: a ``Co-authored-by`` trailer, a "Generated
with" or "Created with/by" line that names an AI tool, or the robot emoji.

The PR title and body are read from the ``PR_TITLE`` and ``PR_BODY`` environment
variables (or ``--title`` / ``--body``). CI passes them through ``env:`` so untrusted
PR text is never interpolated into a shell command.

Usage::

    python scripts/ci/check_commit_hygiene.py --base origin/main --head HEAD
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import subprocess  # nosec B404 - argv lists only, never a shell
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

HOOK_PATH = Path(__file__).resolve().parents[1] / "hooks" / "reject_ai_trailers.py"
RECORD_SEP = "\x1e"
FIELD_SEP = "\x1f"


def _load_hook(path: Path = HOOK_PATH) -> ModuleType:
    spec = importlib.util.spec_from_file_location("reject_ai_trailers", path)
    if spec is None or spec.loader is None:  # pragma: no cover - only if the file is missing
        msg = f"cannot load {path}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_HOOK = _load_hook()


@dataclass(frozen=True)
class Commit:
    """A commit's SHA and full message."""

    sha: str
    message: str


@dataclass(frozen=True)
class Finding:
    """One attribution problem in one piece of text."""

    where: str
    reason: str


def find_violations(text: str) -> list[str]:
    """Return attribution problems in final (already committed or published) text."""
    reasons: list[str] = _HOOK.find_violations(text, git_comments=False)
    return reasons


def list_commits(base: str, head: str) -> list[Commit]:
    """Return the commits in ``base..head`` with their full messages, oldest first.

    Raises:
        RuntimeError: If git fails, for example because a ref is unknown.
    """
    result = subprocess.run(  # noqa: S603  # nosec B603 B607 - fixed git argv, no shell
        [  # noqa: S607 - git is resolved from PATH on purpose
            "git",
            "log",
            "--reverse",
            f"--format=%H{FIELD_SEP}%B{RECORD_SEP}",
            f"{base}..{head}",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if result.returncode != 0:
        msg = f"git log {base}..{head} failed: {result.stderr.strip()}"
        raise RuntimeError(msg)
    return parse_log(result.stdout)


def parse_log(output: str) -> list[Commit]:
    """Parse ``git log`` output written with :data:`FIELD_SEP` and :data:`RECORD_SEP`."""
    commits: list[Commit] = []
    for raw in output.split(RECORD_SEP):
        record = raw.strip("\n")
        if not record:
            continue
        sha, _, message = record.partition(FIELD_SEP)
        commits.append(Commit(sha=sha.strip(), message=message))
    return commits


def check(commits: Sequence[Commit], title: str | None, body: str | None) -> list[Finding]:
    """Return every finding across the commits, PR title and PR body."""
    findings = [
        Finding(where=f"commit {c.sha[:12]}", reason=reason)
        for c in commits
        for reason in find_violations(c.message)
    ]
    for where, text in (("PR title", title), ("PR body", body)):
        if text:
            findings.extend(Finding(where=where, reason=r) for r in find_violations(text))
    return findings


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--base", required=True, help="base ref or SHA (excluded)")
    parser.add_argument("--head", default="HEAD", help="head ref or SHA (default: HEAD)")
    parser.add_argument("--title", default=None, help="PR title (default: $PR_TITLE)")
    parser.add_argument("--body", default=None, help="PR body (default: $PR_BODY)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the check; return 0 when clean, 1 on findings, 2 when git fails."""
    args = build_parser().parse_args(argv)
    title = args.title if args.title is not None else os.environ.get("PR_TITLE")
    body = args.body if args.body is not None else os.environ.get("PR_BODY")
    try:
        commits = list_commits(args.base, args.head)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    findings = check(commits, title, body)
    scanned = f"{len(commits)} commit(s)" + (", PR title" if title else "")
    scanned += ", PR body" if body else ""
    if not findings:
        print(f"commit hygiene OK: scanned {scanned} in {args.base}..{args.head}")
        return 0
    for finding in findings:
        # GitHub Actions reads ::error:: workflow commands from stdout.
        print(f"::error::{finding.where}: {finding.reason}")
    print(
        f"{len(findings)} problem(s) in {scanned}. Remove AI attribution and "
        "Co-authored-by trailers (reword commits, edit the PR); see CONTRIBUTING.md.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
