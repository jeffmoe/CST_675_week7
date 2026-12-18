#!/usr/bin/env python3
"""Commit-msg hook: reject AI attribution in commit messages.

Fails when the message contains a ``Co-authored-by:`` trailer (any author), or a
"Generated with/by" or "Created with/by" line that names an AI tool. Git comment
lines (``#``) and everything below the ``git commit -v`` scissors line are ignored.

Usage (pre-commit passes the message file path)::

    python scripts/hooks/reject_ai_trailers.py .git/COMMIT_EDITMSG
"""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from pathlib import Path

SCISSORS = "# ------------------------ >8 ------------------------"

AI_TOOLS = (
    r"claude(?:\s+code)?",
    r"anthropic",
    r"chat\s*gpt",
    r"gpt[-\s]?\d*\w*",
    r"openai",
    r"codex",
    r"(?:github\s+)?copilot",
    r"gemini",
    r"bard",
    r"cursor",
    r"windsurf",
    r"codeium",
    r"tabnine",
    r"aider",
    r"devin",
    r"amazon\s+q",
    r"codewhisperer",
    r"llama",
    r"mistral",
    r"deepseek",
    r"grok",
    r"an?\s+(?:ai|llm)(?:\s+\w+)?",
    r"ai",
    r"llm",
)

CO_AUTHOR_RE = re.compile(r"^\s*co-authored-by\s*:", re.IGNORECASE | re.MULTILINE)
GENERATED_RE = re.compile(
    r"\b(?:generated|created)\s+(?:with|by|using)\b\W*(?:" + "|".join(AI_TOOLS) + r")\b",
    re.IGNORECASE,
)
ROBOT_EMOJI = "\N{ROBOT FACE}"


def strip_comments(message: str) -> str:
    """Drop git comment lines and anything after the verbose-commit scissors line."""
    body, _, _ = message.partition(SCISSORS)
    return "\n".join(line for line in body.splitlines() if not line.lstrip().startswith("#"))


def find_violations(message: str, *, git_comments: bool = True) -> list[str]:
    """Return a human-readable reason for each attribution pattern in ``message``.

    Args:
        message: Commit message, PR title or PR body.
        git_comments: Treat ``#`` lines and the scissors line as git comments and ignore
            them. True for a message being written; False for text that is already final,
            such as stored commits or a Markdown PR body where ``#`` starts a heading.
    """
    text = strip_comments(message) if git_comments else message
    reasons: list[str] = []
    if CO_AUTHOR_RE.search(text):
        reasons.append("contains a Co-authored-by trailer")
    match = GENERATED_RE.search(text)
    if match:
        reasons.append(f"contains AI attribution: {match.group(0).strip()!r}")
    if ROBOT_EMOJI in text:
        reasons.append("contains the robot emoji used by AI attribution footers")
    return reasons


def main(argv: Sequence[str] | None = None) -> int:
    """Check the commit message file named in ``argv``; return 0 if clean, 1 otherwise."""
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        print("usage: reject_ai_trailers.py COMMIT_MSG_FILE", file=sys.stderr)
        return 2
    message = Path(args[0]).read_text(encoding="utf-8", errors="replace")
    reasons = find_violations(message)
    for reason in reasons:
        print(f"commit message rejected: {reason}", file=sys.stderr)
    if reasons:
        print("Remove AI attribution and trailers; see CONTRIBUTING.md.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
