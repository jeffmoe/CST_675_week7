"""Write ``report.docx`` from the rendered Markdown, with APA 7 styles.

Two routes, picked by :func:`write_docx`:

- **pandoc** (preferred): pandoc's own reference document is patched with APA styles
  (Times New Roman 12 pt, double spacing, single-spaced tables; Level 1 headings centred
  bold, Level 2 flush left bold, Level 3 flush left bold italic) and a ``Reference``
  paragraph style with a 0.5-inch hanging indent. The References section is wrapped
  in that style, ``#`` becomes the title, and figures are embedded from ``figures/``.
- **python-docx** (when pandoc is not installed): a small converter for the Markdown
  subset the template writes: headings, paragraphs with bold, italic and code, lists,
  pipe tables, images and display equations (kept as LaTeX text).
"""

from __future__ import annotations

import dataclasses
import importlib
import logging
import re
import shutil
import subprocess  # nosec B404 - argv lists only, never a shell
import tempfile
import zipfile
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from rl_inventory.report.render import ReportError

logger = logging.getLogger(__name__)

REFERENCE_STYLE = "Reference"
REFERENCES_HEADING = "References"
FONT = "Times New Roman"
HALF_POINTS = 24  # 12 pt
DOUBLE_LINE = 480  # 240ths of a line, "auto" rule: double spacing
SINGLE_LINE = 240
HANGING_TWIPS = 720  # 0.5 inch
IMAGE_WIDTH_INCHES = 6.0

_RUN = (
    f'<w:rPr><w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:eastAsia="{FONT}" w:cs="{FONT}"/>'
    "{extra}"
    f'<w:color w:val="000000"/><w:sz w:val="{HALF_POINTS}"/><w:szCs w:val="{HALF_POINTS}"/>'
    "</w:rPr>"
)


@dataclasses.dataclass(frozen=True)
class _Style:
    style_id: str
    name: str
    justify: str = "left"
    bold: bool = False
    italic: bool = False
    outline: int | None = None
    indent: str = ""
    line: int = DOUBLE_LINE


APA_STYLES = (
    _Style("Normal", "Normal"),
    _Style("BodyText", "Body Text"),
    _Style("FirstParagraph", "First Paragraph"),
    _Style("Compact", "Compact", line=SINGLE_LINE),  # table cells and tight lists
    _Style("Title", "Title", justify="center", bold=True),
    _Style("Heading1", "heading 1", justify="center", bold=True, outline=0),
    _Style("Heading2", "heading 2", bold=True, outline=1),
    _Style("Heading3", "heading 3", bold=True, italic=True, outline=2),
    _Style(
        REFERENCE_STYLE,
        REFERENCE_STYLE,
        indent=f'<w:ind w:left="{HANGING_TWIPS}" w:hanging="{HANGING_TWIPS}"/>',
    ),
)
"""The APA 7 paragraph styles written into pandoc's reference document."""


def _style_xml(style: _Style) -> str:
    extra = ("<w:b/><w:bCs/>" if style.bold else "") + ("<w:i/><w:iCs/>" if style.italic else "")
    based = "" if style.style_id == "Normal" else '<w:basedOn w:val="Normal"/>'
    custom = ' w:customStyle="1"' if style.style_id == REFERENCE_STYLE else ""
    outline = "" if style.outline is None else f'<w:outlineLvl w:val="{style.outline}"/>'
    keep = "<w:keepNext/><w:keepLines/>" if style.outline is not None else ""
    return (
        f'<w:style w:type="paragraph"{custom} w:styleId="{style.style_id}">'
        f'<w:name w:val="{style.name}"/>{based}<w:qFormat/>'
        f'<w:pPr>{keep}<w:spacing w:before="0" w:after="0" w:line="{style.line}" '
        f'w:lineRule="auto"/>{style.indent}<w:jc w:val="{style.justify}"/>{outline}</w:pPr>'
        f"{_RUN.format(extra=extra)}</w:style>"
    )


def apa_styles(styles_xml: str) -> str:
    """``word/styles.xml`` with every style in :data:`APA_STYLES` replaced or added.

    Works on the text, so the file's namespace declarations stay exactly as they were.

    Raises:
        ReportError: If the text has no ``</w:styles>``.
    """
    if "</w:styles>" not in styles_xml:
        msg = "styles.xml has no </w:styles> element"
        raise ReportError(msg)
    out = styles_xml
    for style in APA_STYLES:
        pattern = re.compile(
            rf'<w:style\b[^>]*w:styleId="{style.style_id}"[^>]*>.*?</w:style>', re.DOTALL
        )
        xml = _style_xml(style)
        out, n = pattern.subn(xml.replace("\\", "\\\\"), out, count=1)
        if n == 0:
            out = out.replace("</w:styles>", xml + "</w:styles>", 1)
    return out


def patch_reference_doc(source: bytes, dest: Path) -> Path:
    """Write ``dest``: the ``.docx`` in ``source`` with :func:`apa_styles` applied."""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "reference.docx"
        src.write_bytes(source)
        with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = zin.read(item.filename)
                if item.filename == "word/styles.xml":
                    data = apa_styles(data.decode("utf-8")).encode("utf-8")
                zout.writestr(item, data)
    return dest


def _references_span(lines: Sequence[str]) -> tuple[int, int] | None:
    start = next(
        (i for i, line in enumerate(lines) if re.fullmatch(rf"#+ {REFERENCES_HEADING}\s*", line)),
        None,
    )
    if start is None:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("#")), len(lines))
    return start, end


def pandoc_markdown(text: str) -> str:
    """The Markdown pandoc reads: the References entries wrapped in the hanging style."""
    lines = text.splitlines()
    span = _references_span(lines)
    if span is None:
        return text
    start, end = span
    body = lines[start + 1 : end]
    wrapped = ["", f'::: {{custom-style="{REFERENCE_STYLE}"}}', *body, ":::", ""]
    return "\n".join([*lines[: start + 1], *wrapped, *lines[end:]]) + "\n"


Runner = Callable[[Sequence[str]], bytes]


def _run(args: Sequence[str]) -> bytes:
    try:
        done = subprocess.run(list(args), check=True, capture_output=True)  # noqa: S603  # nosec B603
    except subprocess.CalledProcessError as exc:
        msg = f"pandoc failed: {exc.stderr.decode('utf-8', 'replace').strip()}"
        raise ReportError(msg) from exc
    return done.stdout


def write_docx_pandoc(markdown: Path, out: Path, pandoc: str, run: Runner = _run) -> Path:
    """Convert ``markdown`` with pandoc, figures resolved from its folder."""
    with tempfile.TemporaryDirectory() as tmp:
        ref = patch_reference_doc(
            run([pandoc, "--print-default-data-file", "reference.docx"]),
            Path(tmp) / "apa-reference.docx",
        )
        source = Path(tmp) / "report.md"
        source.write_text(
            pandoc_markdown(markdown.read_text(encoding="utf-8")), encoding="utf-8", newline="\n"
        )
        run(
            [
                pandoc,
                str(source),
                "--from=markdown-implicit_figures",
                "--to=docx",
                "--shift-heading-level-by=-1",
                f"--reference-doc={ref}",
                f"--resource-path={markdown.parent}",
                f"--output={out}",
            ]
        )
    return out


# --- python-docx fallback ----------------------------------------------------------------

_INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*\s][^*]*?\*|`[^`]+`)")
_IMAGE = re.compile(r"^!\[(?P<alt>[^\]]*)\]\((?P<src>[^)]+)\)\s*$")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_BULLET = re.compile(r"^\s*[-*] (?P<text>.*)$")
_NUMBERED = re.compile(r"^\s*\d+\. (?P<text>.*)$")
_HEADING = re.compile(r"^(?P<hashes>#{1,4}) (?P<text>.+?)\s*$")


@dataclasses.dataclass(frozen=True)
class Block:
    """One Markdown block: ``kind`` and its lines."""

    kind: str
    lines: tuple[str, ...]
    level: int = 0


def _block_kind(line: str) -> str:
    if line.startswith("|"):
        return "table"
    if _BULLET.match(line):
        return "bullet"
    if _NUMBERED.match(line):
        return "numbered"
    return "paragraph"


def _fenced(lines: list[str], i: int, fence: str, kind: str) -> tuple[Block, int]:
    end = next((j for j in range(i + 1, len(lines)) if lines[j].strip() == fence), len(lines))
    return Block(kind, tuple(lines[i + 1 : end])), end + 1


def blocks(text: str) -> Iterator[Block]:
    """Split Markdown into blocks (the subset the report template writes)."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped.startswith("```"):
            block, i = _fenced(lines, i, "```", "code")
            yield block
            continue
        if stripped == "$$":
            block, i = _fenced(lines, i, "$$", "equation")
            yield block
            continue
        heading = _HEADING.match(line)
        if heading:
            yield Block("heading", (heading["text"],), len(heading["hashes"]))
            i += 1
            continue
        if _IMAGE.match(stripped):
            yield Block("image", (stripped,))
            i += 1
            continue
        kind = _block_kind(line)
        group = [line]
        i += 1
        while i < len(lines) and lines[i].strip():
            nxt = lines[i]
            if _HEADING.match(nxt) or nxt.strip() in {"$$", "```"} or _IMAGE.match(nxt.strip()):
                break
            if kind in {"bullet", "numbered"} and _block_kind(nxt) == kind:
                yield Block(kind, tuple(group))
                group = [nxt]
            elif kind == "paragraph" and _block_kind(nxt) != "paragraph":
                break
            else:
                group.append(nxt)
            i += 1
        yield Block(kind, tuple(group))


def _add_runs(paragraph: Any, text: str) -> None:
    text = _LINK.sub(r"\1 (\2)", text)
    for part in _INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and part[2:-2]:
            paragraph.add_run(part[2:-2]).bold = True
        elif part.startswith("`") and part.endswith("`"):
            paragraph.add_run(part[1:-1]).font.name = "Courier New"
        elif part.startswith("*") and part.endswith("*") and part[1:-1]:
            paragraph.add_run(part[1:-1]).italic = True
        else:
            paragraph.add_run(part)


def _cells(row: str) -> list[str]:
    return [c.strip() for c in row.strip().strip("|").split("|")]


def _style_document(document: Any, shared: Any) -> None:
    normal = document.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = shared.Pt(12)
    normal.paragraph_format.line_spacing = 2.0
    for name, bold, italic, centre in (
        ("Title", True, False, True),
        ("Heading 1", True, False, True),
        ("Heading 2", True, False, False),
        ("Heading 3", True, True, False),
    ):
        style = document.styles[name]
        style.font.name = FONT
        style.font.size = shared.Pt(12)
        style.font.bold = bold
        style.font.italic = italic
        style.font.color.rgb = shared.RGBColor(0, 0, 0)
        style.paragraph_format.alignment = 1 if centre else 0


def _add_table(document: Any, block: Block) -> None:
    rows = [_cells(r) for r in block.lines if not re.fullmatch(r"[|\s:-]+", r)]
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for r, row in enumerate(rows):
        for c, value in enumerate(row[: len(rows[0])]):
            _add_runs(table.cell(r, c).paragraphs[0], value)


def _add_list(document: Any, block: Block) -> None:
    pattern = _BULLET if block.kind == "bullet" else _NUMBERED
    style = "List Bullet" if block.kind == "bullet" else "List Number"
    match = pattern.match(block.lines[0])
    first = match["text"] if match else block.lines[0]
    text = " ".join([first, *(line.strip() for line in block.lines[1:])])
    _add_runs(document.add_paragraph(style=style), text)


def write_docx_python(markdown: Path, out: Path) -> Path:
    """Convert ``markdown`` with python-docx; figures resolved from its folder.

    Raises:
        ReportError: If python-docx is not installed.
    """
    try:
        docx_module = importlib.import_module("docx")
        shared = importlib.import_module("docx.shared")
    except ImportError as exc:
        msg = "neither pandoc nor python-docx is installed; install one to write the .docx"
        raise ReportError(msg) from exc
    document = docx_module.Document()
    _style_document(document, shared)
    in_references = False
    for block in blocks(markdown.read_text(encoding="utf-8")):
        if block.kind == "heading":
            text = block.lines[0]
            in_references = text == REFERENCES_HEADING
            if block.level == 1:
                _add_runs(document.add_paragraph(style="Title"), text)
            else:
                document.add_heading(text, level=block.level - 1)
        elif block.kind == "image":
            match = _IMAGE.match(block.lines[0])
            if match is not None:  # always: blocks() yields only lines that match
                document.add_picture(
                    str(markdown.parent / match["src"]), width=shared.Inches(IMAGE_WIDTH_INCHES)
                )
        elif block.kind == "table":
            _add_table(document, block)
        elif block.kind in {"bullet", "numbered"}:
            _add_list(document, block)
        elif block.kind in {"code", "equation"}:
            paragraph = document.add_paragraph()
            run = paragraph.add_run("\n".join(block.lines))
            run.font.name = "Courier New" if block.kind == "code" else FONT
            run.italic = block.kind == "equation"
        else:
            paragraph = document.add_paragraph()
            _add_runs(paragraph, " ".join(line.strip() for line in block.lines))
            if in_references:
                paragraph.paragraph_format.left_indent = shared.Inches(0.5)
                paragraph.paragraph_format.first_line_indent = shared.Inches(-0.5)
    document.save(str(out))
    return out


def write_docx(markdown: Path, out: Path, pandoc: str | None = None) -> Path:
    """Write ``out`` from ``markdown``: pandoc when found, python-docx otherwise.

    Args:
        markdown: The rendered report, with its ``figures/`` folder beside it.
        out: The ``.docx`` to write.
        pandoc: The pandoc executable; None looks it up on ``PATH``.

    Raises:
        ReportError: If neither route is available or pandoc fails.
    """
    exe = pandoc if pandoc is not None else shutil.which("pandoc")
    if exe is not None:
        logger.info("writing %s with pandoc (%s)", out, exe)
        return write_docx_pandoc(markdown, out, exe)
    logger.info("pandoc not found; writing %s with python-docx", out)
    return write_docx_python(markdown, out)
