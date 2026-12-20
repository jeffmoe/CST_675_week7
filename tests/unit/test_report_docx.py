"""APA styles and the two .docx routes (rl_inventory.report.docx)."""

from __future__ import annotations

import io
import shutil
import zipfile
from collections.abc import Sequence
from pathlib import Path

import pytest

from rl_inventory.report import docx as rd
from rl_inventory.report.render import ReportError

STYLES = (
    '<?xml version="1.0"?><w:styles xmlns:w="urn:w" xmlns:w14="urn:w14" mc:Ignorable="w14">'
    '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/>'
    '<w:rPr><w:color w:val="4F81BD"/></w:rPr></w:style>'
    '<w:style w:type="paragraph" w:styleId="Other"><w:name w:val="Other"/></w:style>'
    "</w:styles>"
)
MARKDOWN = """# A Title

## Introduction

Body with **bold**, *italic*, `code` and a [link](https://example.org).

- first bullet
- second bullet
  continued

1. numbered

| A | B |
| --- | --- |
| 1 | 2 |

$$
x = 1
$$

```text
code block
```

![Alt text](figures/f.png)

### Sub

## References

Zipkin, P. (2008). Old and new methods. *Operations Research, 56*(5), 1256-1263.

Xin, L. (2021). Capped base-stock. *Operations Research, 69*(1), 61-70.
"""


def minimal_docx(styles: str = STYLES) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/styles.xml", styles)
        z.writestr("word/document.xml", "<w:document/>")
    return buf.getvalue()


def test_apa_styles_replace_headings_and_add_the_reference_style() -> None:
    out = rd.apa_styles(STYLES)
    assert "4F81BD" not in out
    assert 'xmlns:w14="urn:w14" mc:Ignorable="w14"' in out
    h1 = out[out.index('w:styleId="Heading1"') :]
    assert '<w:jc w:val="center"/>' in h1.split("</w:style>")[0]
    assert "<w:b/>" in h1.split("</w:style>")[0]
    h3 = out[out.index('w:styleId="Heading3"') :].split("</w:style>")[0]
    assert "<w:i/>" in h3
    ref = out[out.index('w:styleId="Reference"') :].split("</w:style>")[0]
    assert 'w:hanging="720"' in ref
    compact = out[out.index('w:styleId="Compact"') :].split("</w:style>")[0]
    assert 'w:line="240"' in compact
    assert 'w:styleId="Other"' in out
    assert out.count('w:styleId="Heading1"') == 1
    with pytest.raises(ReportError, match="no </w:styles>"):
        rd.apa_styles("<w:style/>")


def test_patch_reference_doc_rewrites_only_the_styles(tmp_path: Path) -> None:
    out = rd.patch_reference_doc(minimal_docx(), tmp_path / "ref.docx")
    with zipfile.ZipFile(out) as z:
        assert 'w:styleId="Reference"' in z.read("word/styles.xml").decode()
        assert z.read("word/document.xml") == b"<w:document/>"


def test_pandoc_markdown_wraps_only_the_references() -> None:
    text = rd.pandoc_markdown(MARKDOWN)
    before, refs = text.split("## References")
    assert "custom-style" not in before
    assert refs.lstrip().startswith('::: {custom-style="Reference"}')
    assert refs.rstrip().endswith(":::")
    assert "Zipkin" in refs
    assert rd.pandoc_markdown("# No refs\n") == "# No refs\n"


def test_pandoc_markdown_stops_the_wrap_at_the_next_heading() -> None:
    text = rd.pandoc_markdown("## References\n\nA, B. (2020). T.\n\n## Appendix\n\nx\n")
    refs, appendix = text.split("## Appendix")
    assert refs.rstrip().endswith(":::")
    assert "custom-style" not in appendix


def test_write_docx_pandoc_patches_the_reference_doc_and_converts(tmp_path: Path) -> None:
    md = tmp_path / "report.md"
    md.write_text(MARKDOWN, encoding="utf-8")
    calls: list[list[str]] = []

    def run(args: Sequence[str]) -> bytes:
        calls.append(list(args))
        if "--print-default-data-file" in args:
            return minimal_docx()
        source = Path(next(a for a in args if a.endswith("report.md")))
        assert 'custom-style="Reference"' in source.read_text(encoding="utf-8")
        ref = Path(next(a for a in args if a.startswith("--reference-doc="))[16:])
        with zipfile.ZipFile(ref) as z:
            assert 'w:styleId="Reference"' in z.read("word/styles.xml").decode()
        return b""

    rd.write_docx_pandoc(md, tmp_path / "report.docx", "pandoc", run)
    assert calls[0] == ["pandoc", "--print-default-data-file", "reference.docx"]
    convert = calls[1]
    assert "--from=markdown-implicit_figures" in convert
    assert "--shift-heading-level-by=-1" in convert
    assert f"--resource-path={tmp_path}" in convert
    assert f"--output={tmp_path / 'report.docx'}" in convert


def test_a_pandoc_failure_is_a_report_error(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess

    def fail(*_a: object, **_k: object) -> None:
        raise subprocess.CalledProcessError(2, "pandoc", stderr=b"bad input")

    monkeypatch.setattr(rd.subprocess, "run", fail)
    with pytest.raises(ReportError, match="pandoc failed: bad input"):
        rd._run(["pandoc"])


def test_blocks_split_the_template_markdown() -> None:
    kinds = [(b.kind, b.level) for b in rd.blocks(MARKDOWN)]
    assert kinds[:3] == [("heading", 1), ("heading", 2), ("paragraph", 0)]
    assert [k for k, _ in kinds].count("bullet") == 2
    assert ("numbered", 0) in kinds
    for kind in ("table", "equation", "code", "image"):
        assert (kind, 0) in kinds
    bullets = [b for b in rd.blocks(MARKDOWN) if b.kind == "bullet"]
    assert bullets[1].lines == ("- second bullet", "  continued")


def test_write_docx_python_writes_headings_tables_images_and_hanging_refs(
    tmp_path: Path,
) -> None:
    docx = pytest.importorskip("docx")
    figure = tmp_path / "figures" / "f.png"
    figure.parent.mkdir()
    _tiny_png(figure)
    md = tmp_path / "report.md"
    md.write_text(MARKDOWN, encoding="utf-8")
    out = rd.write_docx_python(md, tmp_path / "report.docx")
    doc = docx.Document(str(out))
    styles = [p.style.name for p in doc.paragraphs]
    assert styles[0] == "Title"
    assert "Heading 1" in styles
    assert "Heading 2" in styles
    assert len(doc.tables) == 1
    assert doc.tables[0].cell(1, 1).text == "2"
    assert len(doc.inline_shapes) == 1
    body = next(p for p in doc.paragraphs if p.text.startswith("Body"))
    assert [r.text for r in body.runs if r.bold] == ["bold"]
    assert [r.text for r in body.runs if r.italic] == ["italic"]
    assert "link (https://example.org)" in body.text
    refs = [p for p in doc.paragraphs if p.text.startswith(("Zipkin", "Xin"))]
    assert len(refs) == 2
    assert all(p.paragraph_format.first_line_indent < 0 for p in refs)


def _tiny_png(path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(1, 1))
    ax.plot([0, 1])
    fig.savefig(path, dpi=30)
    plt.close(fig)


def test_write_docx_python_needs_python_docx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(name: str) -> None:
        raise ImportError(name)

    monkeypatch.setattr(rd.importlib, "import_module", missing)
    md = tmp_path / "r.md"
    md.write_text("# T\n", encoding="utf-8")
    with pytest.raises(ReportError, match="neither pandoc nor python-docx"):
        rd.write_docx_python(md, tmp_path / "r.docx")


def test_write_docx_picks_pandoc_when_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    used: list[str] = []
    monkeypatch.setattr(rd, "write_docx_pandoc", lambda md, out, exe: used.append(exe) or out)
    monkeypatch.setattr(rd, "write_docx_python", lambda md, out: used.append("python") or out)
    monkeypatch.setattr(rd.shutil, "which", lambda _n: "/usr/bin/pandoc")
    rd.write_docx(tmp_path / "r.md", tmp_path / "r.docx")
    monkeypatch.setattr(rd.shutil, "which", lambda _n: None)
    rd.write_docx(tmp_path / "r.md", tmp_path / "r.docx")
    rd.write_docx(tmp_path / "r.md", tmp_path / "r.docx", pandoc="pandoc.exe")
    assert used == ["/usr/bin/pandoc", "python", "pandoc.exe"]


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc is not installed")
def test_real_pandoc_writes_a_docx_with_hanging_references(tmp_path: Path) -> None:
    figure = tmp_path / "figures" / "f.png"
    figure.parent.mkdir()
    _tiny_png(figure)
    md = tmp_path / "report.md"
    md.write_text(MARKDOWN, encoding="utf-8")
    out = rd.write_docx(md, tmp_path / "report.docx")
    with zipfile.ZipFile(out) as z:
        document = z.read("word/document.xml").decode()
    assert document.count('<w:pStyle w:val="Reference"') == 2
    assert "<a:blip " in document
