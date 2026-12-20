#!/usr/bin/env python3
"""Check relative links in the Markdown docs: the target is tracked and the anchor exists.

Usage::

    python scripts/ci/check_doc_links.py              # README.md, CONTRIBUTING.md, docs/**/*.md
    python scripts/ci/check_doc_links.py FILE.md ...  # only these files

A link is checked when it is relative (no ``http:``, ``https:``, ``mailto:`` or other
scheme). Its target must be a file or folder that git tracks, or a new file that is not
git-ignored (so the check passes before a commit). A link to a git-ignored path, such as
``data/`` or ``results/``, works only on one machine and fails here as it would on
GitHub. In CI, on a clean checkout, the two sets are the same.
A ``#fragment`` must match a heading of the target Markdown file, slugged the way GitHub
does it. Links inside code spans and fenced code blocks are ignored. External links are
not fetched.
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import subprocess  # nosec B404 - fixed git argv, never a shell
import sys
from collections.abc import Iterable, Iterator, Sequence
from pathlib import PurePosixPath

INLINE_RE = re.compile(
    r"!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*(<[^>]*>|[^)\s]+)(?:\s+\"[^\"]*\")?\s*\)"
)
REFDEF_RE = re.compile(r"^\s{0,3}\[[^\]]+\]:\s*(<[^>]*>|\S+)")
HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.*?)\s*#*\s*$")
SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
CODE_SPAN_RE = re.compile(r"(`+).*?\1")
DEFAULT_GLOBS = ("README.md", "CONTRIBUTING.md", "CHANGELOG.md", "docs/")


@dataclasses.dataclass(frozen=True)
class Link:
    """One relative link found in a Markdown file."""

    source: str
    line: int
    target: str


def _lines_outside_code(text: str) -> Iterator[tuple[int, str]]:
    fence: str | None = None
    for n, line in enumerate(text.splitlines(), start=1):
        stripped = line.lstrip()
        marker = stripped[:3]
        if marker in {"```", "~~~"}:
            if fence is None:
                fence = marker
            elif marker == fence:
                fence = None
            continue
        if fence is None:
            yield n, line


def slug(heading: str) -> str:
    """GitHub's anchor for a heading: lower case, punctuation dropped, spaces to hyphens."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", heading)  # a link keeps its text
    text = re.sub(r"[^\w\- ]", "", text.strip().lower())
    return text.replace(" ", "-")


def anchors(text: str) -> set[str]:
    """Every heading anchor of a Markdown text, with GitHub's -1, -2 suffixes for repeats."""
    seen: dict[str, int] = {}
    out: set[str] = set()
    for _, line in _lines_outside_code(text):
        match = HEADING_RE.match(line)
        if match is None:
            continue
        base = slug(match[2])
        count = seen.get(base, 0)
        seen[base] = count + 1
        out.add(base if count == 0 else f"{base}-{count}")
    return out


def links(source: str, text: str) -> list[Link]:
    """Relative links of a Markdown text (code excluded), with their line numbers."""
    found = []
    for n, line in _lines_outside_code(text):
        bare = CODE_SPAN_RE.sub("", line)
        targets = [m[1] for m in INLINE_RE.finditer(bare)]
        ref = REFDEF_RE.match(bare)
        if ref:
            targets.append(ref[1])
        for raw in targets:
            target = raw.strip("<>")
            if target and not SCHEME_RE.match(target):
                found.append(Link(source, n, target))
    return found


def resolve(source: str, target: str) -> tuple[str, str]:
    """The repository path a link points to (POSIX, normalised) and its fragment."""
    path, _, fragment = target.partition("#")
    if not path:
        return source, fragment
    base = PurePosixPath(source).parent
    parts: list[str] = []
    for part in (base / path).parts if not path.startswith("/") else PurePosixPath(path[1:]).parts:
        if part == "..":
            if parts:
                parts.pop()
        elif part not in {".", ""}:
            parts.append(part)
    return "/".join(parts), fragment


def check(
    files: dict[str, str], tracked: Iterable[str], read: dict[str, str] | None = None
) -> list[str]:
    """Problems in ``files`` (path to text) given the tracked paths.

    Args:
        files: The Markdown files to check, path to text.
        tracked: Every tracked path (POSIX).
        read: Text of other tracked Markdown files, for anchors; defaults to ``files``.
    """
    tracked_set = set(tracked)
    folders = {str(p) for t in tracked_set for p in PurePosixPath(t).parents}
    texts = {**(read or {}), **files}
    problems = []
    for source, text in files.items():
        for link in links(source, text):
            path, fragment = resolve(source, link.target)
            where = f"{source}:{link.line}: {link.target}"
            if path not in tracked_set and path not in folders:
                problems.append(f"{where}: target is not a tracked file or folder")
                continue
            if fragment and path.endswith(".md"):
                target_text = texts.get(path)
                if target_text is not None and fragment.lower() not in anchors(target_text):
                    problems.append(f"{where}: no heading with anchor #{fragment}")
    return problems


def tracked_files() -> list[str]:
    """Every path git tracks, plus new files that are not git-ignored."""
    out = subprocess.run(  # nosec B603 B607 - fixed git argv, no shell
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],  # noqa: S607
        check=True,
        capture_output=True,
    ).stdout
    return [p for p in out.decode("utf-8").split("\0") if p]


def default_files(tracked: Sequence[str]) -> list[str]:
    """Tracked Markdown files under the default locations."""
    return [
        p
        for p in tracked
        if p.endswith(".md")
        and any(p == g or (g.endswith("/") and p.startswith(g)) for g in DEFAULT_GLOBS)
    ]


def main(argv: Sequence[str] | None = None) -> int:
    """Check the files (default: the tracked docs); print each problem; 1 if any."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", help="Markdown files (default: tracked docs)")
    args = parser.parse_args(argv)
    tracked = tracked_files()
    names = [f.replace("\\", "/") for f in args.files] or default_files(tracked)

    def text(path: str) -> str:
        with open(path, encoding="utf-8") as handle:
            return handle.read()

    files = {name: text(name) for name in names}
    others = {p: text(p) for p in tracked if p.endswith(".md") and p not in files}
    problems = check(files, tracked, others)
    for line in problems:
        print(line, file=sys.stderr)
    if problems:
        return 1
    print(f"doc links OK ({len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
