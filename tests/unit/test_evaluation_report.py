"""Figures and summary.md from a synthetic report."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from fixtures import report_factory as rf
from rl_inventory.evaluation import figures
from rl_inventory.evaluation.summary import build_summary, strengths_and_weaknesses, write_summary

PNG = b"\x89PNG"
EXPECTED = {
    "cost_by_policy",
    "cost_components_by_policy",
    "fill_rate_by_store",
    "floor_tradeoff",
    "snap_gap",
    "segment_heatmap",
    "stress_results",
    "action_histogram",
    "feature_importance",
}


@pytest.fixture(scope="module")
def report() -> dict[str, Any]:
    return rf.report()


def test_every_figure_is_written(report: dict[str, Any], tmp_path: Path) -> None:
    written = figures.write_figures(report, tmp_path)
    assert set(written) == EXPECTED
    for path in written.values():
        assert path.is_file()
        assert path.stat().st_size > 1000
        assert path.read_bytes()[:4] == PNG


def test_figures_are_skipped_without_data(tmp_path: Path) -> None:
    assert figures.write_figures({}, tmp_path) == {}
    assert not list(tmp_path.iterdir())


def test_figures_without_stress_skip_the_stress_chart(tmp_path: Path) -> None:
    written = figures.write_figures(rf.report(stress=False, replications=1), tmp_path)
    assert "stress_results" not in written
    assert "cost_by_policy" in written


def test_summary_has_every_section(report: dict[str, Any], tmp_path: Path) -> None:
    text = build_summary(report)
    for heading in (
        "# Evaluation fixture",
        "## Gate B",
        "## Hypotheses (plan Section 7)",
        "## Holdout results (base case)",
        "### Paired differences against the best baseline",
        "## Stores",
        "## Segments (category / velocity)",
        "## Floors (plan 2.6)",
        "## Stress scenarios (plan 2.7)",
        "## Policy diagnostics (base case)",
        "## Feature importance (PPO)",
        "## Strengths",
        "## Weaknesses",
    ):
        assert heading in text, heading
    assert "Overall: **mixed**" in text
    assert "SHAP" in text
    assert "| H4 |" in text
    assert "**not supported**" in text
    path = write_summary(report, tmp_path / "summary.md")
    assert path.read_text(encoding="utf-8") == text


def test_strengths_and_weaknesses_follow_the_thresholds(report: dict[str, Any]) -> None:
    good, bad = strengths_and_weaknesses(report)
    assert any("passes Gate B in: FOODS/slow" in g for g in good)
    assert any("Baselines win (Gate B fails) in: HOBBIES/fast" in b for b in bad)
    assert any(b.startswith("H4 not supported") for b in bad)
    assert not any("Low action entropy" in b for b in bad)

    stuck = copy.deepcopy(report)
    d = stuck["diagnostics"]["ppo"]
    d.update(entropy_bits=0.2, top_share=0.95, top_k=21, share_kmax=0.95, days_of_cover_held=20)
    _, bad = strengths_and_weaknesses(stuck)
    assert any("Low action entropy" in b for b in bad)
    assert any("stuck" in b for b in bad)
    assert any(b.startswith("Hoarding: k = 21") for b in bad)
    assert any("holds 20.0 days of cover" in b for b in bad)


def test_never_rounds_a_missing_value_into_a_pass(report: dict[str, Any]) -> None:
    broken = copy.deepcopy(report)
    broken["scenarios"]["base"]["saving_pct"]["ppo"] = None
    del broken["diagnostics"]["ppo"]["entropy_bits"]
    good, bad = strengths_and_weaknesses(broken)
    assert "PPO's cost saving could not be computed." in bad
    assert "Action diagnostics are missing for PPO." in bad
    assert not any("cost" in g and "less" in g for g in good)


def test_incomplete_gate_is_reported() -> None:
    small = rf.report(stress=False, replications=1)
    text = build_summary(small)
    assert "Stress scenarios: not run" in text
    _, bad = strengths_and_weaknesses(small)
    assert any("H4 not evaluated" in b for b in bad)
