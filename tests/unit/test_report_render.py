"""Template rendering, number filters and figure numbering (rl_inventory.report.render)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from rl_inventory.report import render as rr
from rl_inventory.report.render import ReportError


def template(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "t.md.j2"
    path.write_text(text, encoding="utf-8")
    return path


def png(tmp_path: Path, name: str = "a.png") -> Path:
    path = tmp_path / "src" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x89PNG fake")
    return path


# --- filters -------------------------------------------------------------------------------


def test_number_filters_format_with_units() -> None:
    assert rr.num(19762.589) == "19,762.6"
    assert rr.num(0.998251, 4) == "0.9983"
    assert rr.signed(3468.94) == "+3,468.9"
    assert rr.signed(-1370) == "-1,370.0"
    assert rr.share(0.127) == "12.7%"
    assert rr.share(0.9, 0) == "90%"
    assert rr.percent(-21.29) == "-21.3%"
    assert rr.count(1800) == "1,800"
    stat = {"mean": 19762.6, "low": 19670.3, "high": 19854.9, "n": 10}
    assert rr.ci(stat) == "19,762.6 [19,670.3, 19,854.9]"


@pytest.mark.parametrize("bad", [None, math.nan, math.inf, "12", True])
def test_number_filters_refuse_missing_or_non_numbers(bad: object) -> None:
    with pytest.raises(ReportError):
        rr.num(bad)


def test_ci_needs_an_interval() -> None:
    with pytest.raises(ReportError, match="missing mean or interval"):
        rr.ci({"mean": 1.0, "low": None, "high": 2.0})
    with pytest.raises(ReportError, match="mapping"):
        rr.ci(3.0)


# --- render --------------------------------------------------------------------------------


def test_render_numbers_figures_and_tables_by_first_mention(tmp_path: Path) -> None:
    text = (
        "Costs {{ cost | num(1) }} (Table {{ tab('t') }}, Figure {{ fig('b') }}).\n"
        "See also Figure {{ fig('a') }}.\n"
        "{{ table('t', 'Costs') }}\n"
        "{{ figure('a', 'First', note='A note.') }}\n"
        "{{ figure('b', 'Second') }}\n"
    )
    out = rr.render(
        template(tmp_path, text),
        {"cost": 1234.56},
        {"a": png(tmp_path, "a.png"), "b": png(tmp_path, "b.png")},
    )
    assert "Costs 1,234.6 (Table 1, Figure 1)." in out.text
    assert "See also Figure 2." in out.text
    assert "**Table 1**\n\n*Costs*" in out.text
    assert "**Figure 2**\n\n*First*\n\n![First](figures/a.png)\n\n*Note.* A note." in out.text
    assert "**Figure 1**\n\n*Second*\n\n![Second](figures/b.png)" in out.text
    assert set(out.figures) == {"a", "b"}


def test_a_missing_number_stops_the_build_with_its_line(tmp_path: Path) -> None:
    path = template(tmp_path, "ok\nPPO costs {{ m.ppo.total_cost | num }}.\n")
    with pytest.raises(ReportError, match=r"missing value \(t\.md\.j2, line 2\).*total_cost"):
        rr.render(path, {"m": {"ppo": {}}}, {})


def test_a_missing_key_printed_directly_stops_the_build(tmp_path: Path) -> None:
    with pytest.raises(ReportError, match="missing value"):
        rr.render(template(tmp_path, "{{ m.nothing }}"), {"m": {}}, {})


@pytest.mark.parametrize("value", [None, math.nan])
def test_none_or_nan_cannot_be_printed(tmp_path: Path, value: object) -> None:
    with pytest.raises(ReportError, match=r"None|NaN"):
        rr.render(template(tmp_path, "x = {{ v }}"), {"v": value}, {})


def test_a_none_number_in_a_filter_stops_the_build(tmp_path: Path) -> None:
    with pytest.raises(ReportError, match="missing number"):
        rr.render(template(tmp_path, "{{ v | num }}"), {"v": None}, {})


def test_figure_errors(tmp_path: Path) -> None:
    unknown = template(tmp_path, "Figure {{ fig('zzz') }}")
    with pytest.raises(ReportError, match="unknown figure 'zzz'"):
        rr.render(unknown, {}, {"a": png(tmp_path)})
    missing = template(tmp_path, "Figure {{ fig('a') }}\n{{ figure('a', 'A') }}")
    with pytest.raises(ReportError, match="source image not found"):
        rr.render(missing, {}, {"a": tmp_path / "nope.png"})
    twice = template(tmp_path, "{{ fig('a') }}{{ figure('a', 'A') }}{{ figure('a', 'A') }}")
    with pytest.raises(ReportError, match="placed twice"):
        rr.render(twice, {}, {"a": png(tmp_path)})
    untitled = template(tmp_path, "{{ fig('a') }}{{ figure('a', ' ') }}")
    with pytest.raises(ReportError, match="no title"):
        rr.render(untitled, {}, {"a": png(tmp_path)})


def test_every_figure_is_referred_to_and_every_reference_is_placed(tmp_path: Path) -> None:
    unmentioned = template(tmp_path, "{{ figure('a', 'A') }}")
    with pytest.raises(ReportError, match="never referred to in the text: a"):
        rr.render(unmentioned, {}, {"a": png(tmp_path)})
    unplaced = template(tmp_path, "Table {{ tab('t') }}")
    with pytest.raises(ReportError, match="tables referred to but not placed: t"):
        rr.render(unplaced, {}, {})


def test_template_errors_are_report_errors(tmp_path: Path) -> None:
    with pytest.raises(ReportError, match="not found"):
        rr.render(tmp_path / "missing.j2", {}, {})
    with pytest.raises(ReportError, match="template error"):
        rr.render(template(tmp_path, "{% if %}"), {}, {})


def test_copy_figures_copies_the_used_ones_and_drops_stale_ones(tmp_path: Path) -> None:
    out = tmp_path / "out"
    stale = out / "figures" / "old.png"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"old")
    copied = rr.copy_figures({"eval/a": png(tmp_path)}, out)
    assert copied == [out / "figures" / "eval-a.png"]
    assert copied[0].read_bytes() == b"\x89PNG fake"
    assert not stale.exists()
