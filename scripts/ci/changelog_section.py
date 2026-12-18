#!/usr/bin/env python3
"""Print one version's section of a Keep a Changelog file (used for release notes).

Usage::

    python scripts/ci/changelog_section.py 0.1.0            # or v0.1.0
    python scripts/ci/changelog_section.py 0.1.0 --changelog CHANGELOG.md -o notes.md

Exits 1 if the version has no section or the section is empty, so a tag cannot be
released without notes.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from pathlib import Path

HEADING_RE = re.compile(r"^## \[(?P<version>[^\]]+)\]")
LINK_REF_RE = re.compile(r"^\[[^\]]+\]:\s+\S+")


def extract_section(changelog: str, version: str) -> str | None:
    """Return the body under ``## [version]`` up to the next ``## [`` heading.

    A leading ``v`` on ``version`` is ignored. Link reference definitions
    (``[0.1.0]: https://...``) are dropped. Returns None if there is no such heading.
    """
    wanted = version.removeprefix("v")
    lines = changelog.splitlines()
    start: int | None = None
    for i, line in enumerate(lines):
        match = HEADING_RE.match(line)
        if match is None:
            continue
        if start is not None:
            return _clean(lines[start:i])
        if match.group("version") == wanted:
            start = i + 1
    return None if start is None else _clean(lines[start:])


def _clean(lines: list[str]) -> str:
    kept = [line for line in lines if not LINK_REF_RE.match(line)]
    return "\n".join(kept).strip()


def main(argv: Sequence[str] | None = None) -> int:
    """Write the section to ``--output`` (or stdout); return 1 if it is missing or empty."""
    parser = argparse.ArgumentParser(description="Print one CHANGELOG.md version section.")
    parser.add_argument("version", help="version such as 0.1.0 or v0.1.0")
    parser.add_argument("--changelog", type=Path, default=Path("CHANGELOG.md"))
    parser.add_argument("-o", "--output", type=Path, default=None)
    args = parser.parse_args(argv)

    section = extract_section(args.changelog.read_text(encoding="utf-8"), args.version)
    if not section:
        print(
            f"error: no non-empty '## [{args.version.removeprefix('v')}]' section in "
            f"{args.changelog}",
            file=sys.stderr,
        )
        return 1
    if args.output is None:
        print(section)
    else:
        args.output.write_text(section + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
