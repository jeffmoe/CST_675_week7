#!/usr/bin/env python3
r"""Check a Markdown report's APA 7 citations against its reference list.

Usage::

    python scripts/check_citations.py docs/report/report.md
    python scripts/check_citations.py docs/report/report.md \\
        --sources docs/design/assignment.md --docx docs/report/report.docx

Checks:

- every in-text citation, parenthetical ``(Author, 2022)`` or narrative
  ``Author (2022)``, has a reference entry with the same first author and year;
- every reference entry is cited at least once;
- "et al." is used for three or more authors, and only then;
- the entries are in alphabetical order (a leading "A", "An" or "The" is ignored);
- the text holds no ``TODO-CITE`` marker;
- with ``--sources``: every entry is in that file's reference list, so no source is
  invented;
- with ``--docx``: every paragraph under the References heading of the Word file has a
  hanging indent, set on the paragraph or through its style.

Exits 1 and prints one line per problem when any check fails.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import re
import sys
import zipfile
from collections.abc import Iterator, Sequence
from pathlib import Path
from xml.etree import ElementTree as ET  # nosec B405 - parses only the .docx the build wrote

YEAR = r"(?:\d{4}[a-z]?|n\.d\.(?:-[a-z])?)"
REFERENCES_RE = re.compile(r"^#{1,6} References\s*$")
HEADING_RE = re.compile(r"^#{1,6} ")
ENTRY_YEAR_RE = re.compile(rf"^(?P<lead>.+?)\s\((?P<year>{YEAR})(?:,[^)]*)?\)\.")
PAREN_RE = re.compile(r"\(([^()]*)\)")
CITE_PART_RE = re.compile(
    rf"^(?P<author>[A-Z\"“*][^;]*?),?[\"”]?\s+(?P<year>{YEAR})(?:,\s*(?:pp?\.|para\.)\s*\S+)?$"
)
NAME = r"[A-Z][\w'\u2019-]+"  # a surname; \u2019 is the typographic apostrophe
NARRATIVE_RE = re.compile(
    rf"\b(?P<author>{NAME}(?: et al\.| (?:&|and) {NAME})?) \((?P<year>{YEAR})\)"
)
PREFIX_RE = re.compile(r"^(?:e\.g\.,?|see also|see|for example,|cf\.)\s+", re.IGNORECASE)
INITIALS_RE = re.compile(r"(?:[A-Z]\.(?:[ -]|-?(?=[A-Z]))?)+\.?")
ARTICLE_RE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)
TODO = "TODO-CITE"
ET_AL_MIN_AUTHORS = 3
TWO_AUTHORS = 2
MAX_STYLE_DEPTH = 10
W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclasses.dataclass(frozen=True)
class Entry:
    """One reference-list entry: its lead (authors or title), year and author count."""

    text: str
    lead: str
    year: str
    authors: int
    line: int

    @property
    def key(self) -> tuple[str, str]:
        """Normalised lead and year, for matching against another reference list."""
        return normalise(self.lead), self.year


@dataclasses.dataclass(frozen=True)
class Citation:
    """One in-text citation."""

    author: str
    year: str
    line: int
    narrative: bool


def normalise(text: str) -> str:
    """Lower case, without Markdown emphasis, escapes, quotes or repeated spaces."""
    text = re.sub(r"[*_\\\"“”]", "", text)
    return re.sub(r"\s+", " ", text).strip().rstrip(".,").lower()


def sort_key(entry: Entry) -> tuple[str, str]:
    """APA order: by lead, a leading article ignored, then year, with "n.d." first."""
    year = "0" + entry.year if entry.year.startswith("n.d.") else "1" + entry.year
    return ARTICLE_RE.sub("", normalise(entry.lead)), year


def count_authors(lead: str) -> int:
    """Authors in an entry's lead ("et al." counts as three); 0 for a group or a title.

    The lead is split at commas; a part made of initials belongs to the name before it.
    A lead with no initials at all is a group author or a title.
    """
    if re.search(r"\bet al\.", lead):
        return 3
    parts = [p.strip().removeprefix("& ").strip() for p in lead.rstrip(".").split(",")]
    initials = [bool(INITIALS_RE.fullmatch(p + ".")) for p in parts if p]
    if not any(initials):
        return 0
    return sum(not i for i in initials)


def paragraphs(lines: Sequence[str], start: int) -> Iterator[tuple[int, str]]:
    """Blank-line separated paragraphs from ``start``, joined; with their first line."""
    buf: list[str] = []
    first = start
    for i in range(start, len(lines)):
        line = lines[i].strip()
        if not line:
            if buf:
                yield first + 1, " ".join(buf)
                buf = []
            continue
        if not buf:
            first = i
        buf.append(line)
    if buf:
        yield first + 1, " ".join(buf)


def split_report(text: str) -> tuple[list[str], list[str], int]:
    """The body lines, the reference lines and the line number where the list starts.

    Raises:
        ValueError: If there is no References heading.
    """
    lines = text.splitlines()
    start = next((i for i, line in enumerate(lines) if REFERENCES_RE.match(line)), None)
    if start is None:
        msg = "no References heading"
        raise ValueError(msg)
    end = next((i for i in range(start + 1, len(lines)) if HEADING_RE.match(lines[i])), len(lines))
    return lines[:start] + lines[end:], lines[start + 1 : end], start + 1


def parse_entries(lines: Sequence[str], offset: int = 0) -> list[Entry]:
    """Reference entries, one per paragraph.

    Raises:
        ValueError: If a paragraph has no ``Lead (Year).`` start.
    """
    out = []
    for line, text in paragraphs(lines, 0):
        match = ENTRY_YEAR_RE.match(text)
        if match is None:
            msg = f"line {line + offset}: reference entry has no '(Year).': {text[:60]}"
            raise ValueError(msg)
        lead = match["lead"]
        out.append(Entry(text, lead, match["year"], count_authors(lead), line + offset))
    return out


def _strip_code(lines: Sequence[str]) -> list[str]:
    out, fenced = [], False
    for line in lines:
        if line.strip().startswith("```"):
            fenced = not fenced
            out.append("")
            continue
        out.append("" if fenced else re.sub(r"`[^`]*`", "", line))
    return out


def find_citations(lines: Sequence[str]) -> list[Citation]:
    """Parenthetical and narrative citations in the body, paragraph by paragraph.

    Code is skipped. A citation may wrap across lines; its line is the paragraph's first.
    """
    found = []
    for n, line in paragraphs(_strip_code(lines), 0):
        for group in PAREN_RE.findall(line):
            for raw in group.split(";"):
                part = PREFIX_RE.sub("", raw.strip())
                match = CITE_PART_RE.match(part)
                if match:
                    found.append(Citation(match["author"], match["year"], n, narrative=False))
        for match in NARRATIVE_RE.finditer(line):
            found.append(Citation(match["author"], match["year"], n, narrative=True))
    return found


def _names(author: str) -> tuple[str, str | None, bool]:
    et_al = "et al." in author
    cleaned = normalise(author.replace("et al.", ""))
    parts = re.split(r"\s+(?:&|and)\s+", cleaned, maxsplit=1)
    return parts[0].strip(" ,"), (parts[1].strip(" ,") if len(parts) > 1 else None), et_al


def match_entry(citation: Citation, entries: Sequence[Entry]) -> Entry | None:
    """The entry with the citation's year whose lead starts with its first author."""
    first, second, _ = _names(citation.author)
    for entry in entries:
        lead = normalise(entry.lead)
        if entry.year != citation.year or not lead.startswith(first):
            continue
        if second is not None and second not in lead:
            continue
        return entry
    return None


def check_report(text: str, sources: str | None = None) -> list[str]:
    """Every problem in ``text`` (empty when the citations are in order)."""
    try:
        body, ref_lines, ref_start = split_report(text)
        entries = parse_entries(ref_lines, ref_start)
    except ValueError as exc:
        return [str(exc)]
    problems = [
        f"line {n}: {TODO} left in the text" for n, line in enumerate(body, start=1) if TODO in line
    ]
    cited: set[int] = set()
    for c in find_citations(body):
        entry = match_entry(c, entries)
        if entry is None:
            problems.append(f"line {c.line}: ({c.author}, {c.year}) has no reference entry")
            continue
        cited.add(id(entry))
        _, second, et_al = _names(c.author)
        if entry.authors >= ET_AL_MIN_AUTHORS and not et_al:
            problems.append(f"line {c.line}: {c.author} ({c.year}) needs 'et al.' (3+ authors)")
        if et_al and 0 < entry.authors < ET_AL_MIN_AUTHORS:
            problems.append(f"line {c.line}: {c.author} ({c.year}): 'et al.' needs 3+ authors")
        if entry.authors == TWO_AUTHORS and second is None:
            problems.append(f"line {c.line}: {c.author} ({c.year}) should name both authors")
    problems += [
        f"line {e.line}: reference entry is never cited: {e.lead} ({e.year})"
        for e in entries
        if id(e) not in cited
    ]
    for prev, cur in itertools.pairwise(entries):
        if sort_key(cur) < sort_key(prev):
            problems.append(f"line {cur.line}: '{cur.lead}' is out of alphabetical order")
    if sources is not None:
        allowed = {e.key for e in source_entries(sources)}
        problems += [
            f"line {e.line}: not in the allowed source list: {e.lead} ({e.year})"
            for e in entries
            if e.key not in allowed
        ]
    return problems


def source_entries(text: str) -> list[Entry]:
    """Entries of an allowed reference list: every line of ``text`` that starts ``Lead (Year).``.

    Line by line, so an entry right under a heading, with no blank line between, counts.
    """
    out = []
    for n, raw in enumerate(text.splitlines(), start=1):
        match = ENTRY_YEAR_RE.match(raw.strip())
        if match:
            lead = match["lead"]
            out.append(Entry(raw.strip(), lead, match["year"], count_authors(lead), n))
    return out


# --- docx -------------------------------------------------------------------------------


def _hanging_styles(styles: ET.Element) -> set[str]:
    by_id = {s.get(f"{W}styleId"): s for s in styles.iter(f"{W}style")}

    def hanging(style_id: str | None, depth: int = 0) -> bool:
        style = by_id.get(style_id)
        if style is None or depth > MAX_STYLE_DEPTH:
            return False
        ind = style.find(f"{W}pPr/{W}ind")
        if ind is not None and ind.get(f"{W}hanging"):
            return True
        based = style.find(f"{W}basedOn")
        return based is not None and hanging(based.get(f"{W}val"), depth + 1)

    return {sid for sid in by_id if sid is not None and hanging(sid)}


def check_docx(path: Path) -> list[str]:
    """Problems with the hanging indent of the References entries in a ``.docx``."""
    with zipfile.ZipFile(path) as z:
        document = ET.fromstring(z.read("word/document.xml"))  # noqa: S314  # nosec B314
        styles = ET.fromstring(z.read("word/styles.xml"))  # noqa: S314  # nosec B314
    hanging_styles = _hanging_styles(styles)
    problems: list[str] = []
    in_refs = False
    seen = 0
    for p in document.iter(f"{W}p"):
        text = "".join(t.text or "" for t in p.iter(f"{W}t")).strip()
        style_el = p.find(f"{W}pPr/{W}pStyle")
        style = style_el.get(f"{W}val", "") if style_el is not None else ""
        is_heading = style.lower().startswith("heading")
        if is_heading:
            in_refs = text == "References"
            continue
        if not in_refs or not text:
            continue
        seen += 1
        ind = p.find(f"{W}pPr/{W}ind")
        direct = ind is not None and bool(ind.get(f"{W}hanging"))
        if not direct and style not in hanging_styles:
            problems.append(f"{path.name}: reference without a hanging indent: {text[:50]}")
    if seen == 0:
        problems.append(f"{path.name}: no reference entries under a References heading")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Run the checks; print each problem; return 1 if there are any."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", type=Path, help="the Markdown report")
    parser.add_argument("--sources", type=Path, default=None, help="allowed reference list")
    parser.add_argument("--docx", type=Path, default=None, help="Word export to check")
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")  # names such as Žliobaitė
    sources = args.sources.read_text(encoding="utf-8") if args.sources else None
    problems = check_report(args.report.read_text(encoding="utf-8"), sources)
    if args.docx is not None:
        problems += check_docx(args.docx)
    for problem in problems:
        print(f"{args.report}: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"{args.report}: citations OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
