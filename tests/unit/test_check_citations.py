"""Tests for ``scripts/check_citations.py``, the APA 7 citation checker."""

from __future__ import annotations

import importlib.util
import sys
import zipfile
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_citations.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_citations", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_citations"] = module
    spec.loader.exec_module(module)
    return module


cc = _load()

REFERENCES = """## References

Cook, A., Bell, C. D., & Hall, E.-F. (2021). Three authors. *Journal*, 1(2), 3-4.

Lee, J., & Park, S. (2020). Two authors. *Journal*, 5, 6-7.

Smith, J. (2019). One author. Publisher.

The trade body. (n.d.). *A title-led entry*. https://example.org

Use the service. (n.d.-b). *Second undated page*. https://example.org/b
"""

BODY = """# Report

Three authors are cited with et al. (Cook et al., 2021). Two authors are named both
times: Lee and Park (2020) and (e.g., Lee & Park, 2020; Smith, 2019). Smith (2019)
is narrative. Titles lead some entries ("The trade body," n.d.; *Use the service*,
n.d.-b).

`(Nobody, 1999)` in code is skipped.

```text
(Nobody, 1998)
```
"""


def _report(body: str = BODY, references: str = REFERENCES) -> str:
    return body + "\n" + references


def test_a_clean_report_passes() -> None:
    assert cc.check_report(_report()) == []


def test_find_citations_reads_both_forms_and_skips_code() -> None:
    body, _, _ = cc.split_report(_report())
    found = {(c.author, c.year, c.narrative) for c in cc.find_citations(body)}
    assert ("Cook et al.", "2021", False) in found
    assert ("Lee & Park", "2020", False) in found
    assert ("Lee and Park", "2020", True) in found
    assert ("Smith", "2019", True) in found
    assert ("Smith", "2019", False) in found
    assert not any(c[0] == "Nobody" for c in found)


def test_a_citation_wrapped_across_lines_is_found() -> None:
    body = "Text (Smith,\n2019) wraps.\n"
    assert cc.check_report(_report(body, "## References\n\nSmith, J. (2019). T.\n")) == []


@pytest.mark.parametrize(
    ("lead", "expected"),
    [
        ("Cook, A., Bell, C. D., & Hall, E.-F.", 3),
        ("Lee, J., & Park, S.", 2),
        ("Smith, J.", 1),
        ("Žliobaitė, I., Pechenizkiy, M., & Gama, J.", 3),
        ("Madeka, D., et al.", 3),
        ("The trade body.", 0),
        ("U.S. Department of Agriculture, Food and Nutrition Service.", 0),
    ],
)
def test_count_authors(lead: str, expected: int) -> None:
    assert cc.count_authors(lead) == expected


def test_a_citation_without_an_entry_is_reported() -> None:
    problems = cc.check_report(_report(BODY + "\nAlso (Jones, 2018).\n"))
    assert any("(Jones, 2018) has no reference entry" in p for p in problems)


def test_a_wrong_year_does_not_match() -> None:
    problems = cc.check_report(_report(BODY.replace("Smith (2019)", "Smith (2018)")))
    assert any("Smith, 2018" in p for p in problems)


def test_an_uncited_entry_is_reported() -> None:
    refs = REFERENCES + "\nZed, Q. (2000). Never cited.\n"
    problems = cc.check_report(_report(references=refs))
    assert problems == [
        f"line {_report(references=refs).splitlines().index('Zed, Q. (2000). Never cited.') + 1}"
        ": reference entry is never cited: Zed, Q. (2000)"
    ]


def test_et_al_rules() -> None:
    body = "A (Cook, 2021). B (Lee et al., 2020). C (Smith et al., 2019).\n"
    refs = REFERENCES.replace("The trade body", "Zz").replace("Use the service", "Zzz")
    problems = cc.check_report(_report(body, refs))
    assert any("Cook (2021) needs 'et al.'" in p for p in problems)
    assert any("Lee et al. (2020): 'et al.' needs 3+ authors" in p for p in problems)
    assert any("Smith et al. (2019): 'et al.' needs 3+ authors" in p for p in problems)


def test_two_authors_must_both_be_named() -> None:
    problems = cc.check_report(_report(BODY + "\nOnly one (Lee, 2020).\n"))
    assert any("Lee (2020) should name both authors" in p for p in problems)


def test_a_second_author_that_does_not_match_is_not_the_entry() -> None:
    problems = cc.check_report(_report(BODY + "\nWrong (Lee & Kim, 2020).\n"))
    assert any("(Lee & Kim, 2020) has no reference entry" in p for p in problems)


def test_entries_out_of_order_are_reported() -> None:
    refs = (
        "## References\n\nSmith, J. (2019). One.\n\nLee, J., & Park, S. (2020). Two.\n\n"
        "Cook, A., Bell, C. D., & Hall, E.-F. (2021). Three.\n"
    )
    body = "(Cook et al., 2021; Lee & Park, 2020; Smith, 2019)\n"
    problems = cc.check_report(_report(body, refs))
    assert any("'Lee, J., & Park, S.' is out of alphabetical order" in p for p in problems)
    assert any("'Cook, A., Bell, C. D., & Hall, E.-F.' is out of" in p for p in problems)


def test_undated_entries_sort_before_dated_ones_of_the_same_lead() -> None:
    refs = "## References\n\nBody, A. (n.d.). Undated.\n\nBody, A. (2020). Dated.\n"
    body = "(Body, n.d.; Body, 2020)\n"
    assert cc.check_report(_report(body, refs)) == []
    swapped = "## References\n\nBody, A. (2020). Dated.\n\nBody, A. (n.d.). Undated.\n"
    assert any("out of alphabetical order" in p for p in cc.check_report(_report(body, swapped)))


def test_a_leading_article_is_ignored_when_sorting() -> None:
    refs = "## References\n\nThe apple. (2020). A.\n\nBanana, B. (2020). B.\n"
    body = '("The apple," 2020; Banana, 2020)\n'
    assert cc.check_report(_report(body, refs)) == []


def test_todo_cite_is_reported() -> None:
    problems = cc.check_report(_report(BODY + "\nAn unsupported claim (TODO-CITE).\n"))
    assert any("TODO-CITE left in the text" in p for p in problems)


def test_a_report_without_references_is_reported() -> None:
    assert cc.check_report(BODY) == ["no References heading"]


def test_an_entry_without_a_year_is_reported() -> None:
    problems = cc.check_report(_report(references="## References\n\nNo year here.\n"))
    assert len(problems) == 1
    assert "reference entry has no '(Year).'" in problems[0]


def test_text_after_the_reference_list_is_still_checked() -> None:
    text = _report() + "\n## Appendix\n\nLate citation (Jones, 2018).\n"
    assert any("(Jones, 2018) has no reference entry" in p for p in cc.check_report(text))


def test_sources_limit_the_reference_list() -> None:
    sources = "## Readings\nSmith, J. (2019). One author. Publisher.\n" + REFERENCES
    assert cc.check_report(_report(), sources) == []
    problems = cc.check_report(_report(), "## Readings\nSmith, J. (2019). One author.\n")
    assert sum("not in the allowed source list" in p for p in problems) == 4


def test_source_entries_reads_an_entry_right_under_a_heading() -> None:
    entries = cc.source_entries("## Readings\nLevine, S. (2022). Title.\n  \nnot an entry\n")
    assert [(e.lead, e.year, e.line) for e in entries] == [("Levine, S.", "2022", 2)]


# --- docx -------------------------------------------------------------------------------

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _p(text: str, style: str = "", ind: str = "") -> str:
    props = f'<w:pStyle w:val="{style}"/>' if style else ""
    props += ind
    return f"<w:p><w:pPr>{props}</w:pPr><w:r><w:t>{text}</w:t></w:r></w:p>"


def _docx(path: Path, paragraphs: str, styles: str = "") -> Path:
    document = f'<w:document xmlns:w="{W_NS}"><w:body>{paragraphs}</w:body></w:document>'
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", document)
        z.writestr("word/styles.xml", f'<w:styles xmlns:w="{W_NS}">{styles}</w:styles>')
    return path


HANGING = '<w:ind w:left="720" w:hanging="720"/>'
STYLES = (
    f'<w:style w:styleId="Base"><w:pPr>{HANGING}</w:pPr></w:style>'
    '<w:style w:styleId="Reference"><w:basedOn w:val="Base"/></w:style>'
    '<w:style w:styleId="Loop"><w:basedOn w:val="Loop"/></w:style>'
)


def test_check_docx_accepts_a_direct_or_inherited_hanging_indent(tmp_path: Path) -> None:
    body = (
        _p("Intro", "Heading1")
        + _p("Body text without an indent.")
        + _p("References", "Heading1")
        + _p("A, B. (2020). Direct.", ind=HANGING)
        + _p("C, D. (2021). Through the style.", "Reference")
        + _p("")
    )
    assert cc.check_docx(_docx(tmp_path / "ok.docx", body, STYLES)) == []


def test_check_docx_reports_a_missing_indent(tmp_path: Path) -> None:
    body = (
        _p("References", "Heading1")
        + _p("A, B. (2020). Flat.", "BodyText")
        + _p("C, D. (2021). Cyclic style.", "Loop")
        + _p("Appendix", "Heading1")
        + _p("Not a reference.")
    )
    problems = cc.check_docx(_docx(tmp_path / "bad.docx", body, STYLES))
    assert problems == [
        "bad.docx: reference without a hanging indent: A, B. (2020). Flat.",
        "bad.docx: reference without a hanging indent: C, D. (2021). Cyclic style.",
    ]


def test_check_docx_reports_no_references(tmp_path: Path) -> None:
    problems = cc.check_docx(_docx(tmp_path / "none.docx", _p("Only text")))
    assert problems == ["none.docx: no reference entries under a References heading"]


# --- main -------------------------------------------------------------------------------


def test_main_returns_0_for_a_clean_report(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "report.md"
    report.write_text(_report(), encoding="utf-8")
    sources = tmp_path / "sources.md"
    sources.write_text(REFERENCES, encoding="utf-8")
    body = _p("References", "Heading1") + _p("A, B. (2020). T.", ind=HANGING)
    docx = _docx(tmp_path / "report.docx", body)
    assert cc.main([str(report), "--sources", str(sources), "--docx", str(docx)]) == 0
    assert "citations OK" in capsys.readouterr().out


def test_main_returns_1_and_prints_each_problem(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "report.md"
    report.write_text(_report(BODY + "\n(Jones, 2018) and TODO-CITE.\n"), encoding="utf-8")
    assert cc.main([str(report)]) == 1
    err = capsys.readouterr().err.splitlines()
    assert len(err) == 2
    assert all(line.startswith(str(report)) for line in err)
