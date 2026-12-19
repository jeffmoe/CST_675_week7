"""Gate B: pass, fail, mixed-segment and incomplete cases."""

from __future__ import annotations

import json

import pytest

from rl_inventory.evaluation.gate import best_baseline, gate_b

BASELINES = ("base_stock", "ss")


def _cell(cost: float, fill: float) -> dict[str, float]:
    return {"cost": cost, "fill_rate": fill}


def _scenario(ppo: dict[str, tuple[float, float]]) -> dict[str, dict[str, dict[str, float]]]:
    """Baselines fixed: ``ss`` is best in A (cost 90), ``base_stock`` in B (cost 50)."""
    return {
        "ppo": {seg: _cell(*v) for seg, v in ppo.items()},
        "base_stock": {"A": _cell(100, 0.95), "B": _cell(50, 0.95)},
        "ss": {"A": _cell(90, 0.95), "B": _cell(60, 0.97)},
    }


def test_best_baseline_per_segment() -> None:
    stats = _scenario({"A": (1, 1), "B": (1, 1)})
    assert best_baseline(stats, BASELINES, "A") == "ss"
    assert best_baseline(stats, BASELINES, "B") == "base_stock"
    with pytest.raises(ValueError, match="no baseline"):
        best_baseline(stats, BASELINES, "C")


def test_pass_everywhere() -> None:
    good = _scenario({"A": (80, 0.96), "B": (40, 0.95)})
    result = gate_b(
        {"base": good, "stress1": good},
        segments=["A", "B"],
        baselines=BASELINES,
        stress_scenarios=["stress1"],
    )
    assert result.overall == "pass"
    assert result.choice() == {"A": "ppo", "B": "ppo"}
    assert result.stress_evaluated
    a = result.segments[0].checks[0]
    assert a.best_baseline == "ss"
    assert a.saving_pct == pytest.approx(100 * 10 / 90)


def test_fail_on_cost_or_fill_rate() -> None:
    stats = _scenario({"A": (95, 0.99), "B": (40, 0.90)})  # A dearer, B lower fill
    result = gate_b(
        {"base": stats, "s": stats},
        segments=["A", "B"],
        baselines=BASELINES,
        stress_scenarios=["s"],
    )
    assert result.overall == "fail"
    assert result.choice() == {"A": "ss", "B": "base_stock"}
    a, b = result.segments
    assert not a.checks[0].cheaper
    assert a.checks[0].fill_ok
    assert b.checks[0].cheaper
    assert not b.checks[0].fill_ok
    assert a.failed_in == ("base", "s")


def test_equal_cost_is_not_a_pass_and_tolerance_allows_shortfall() -> None:
    tie = _scenario({"A": (90, 0.95), "B": (40, 0.949)})
    result = gate_b(
        {"base": tie, "s": tie},
        segments=["A", "B"],
        baselines=BASELINES,
        stress_scenarios=["s"],
        tolerance=0.002,
    )
    verdicts = {s.segment: s.verdict for s in result.segments}
    assert verdicts == {"A": "fail", "B": "pass"}


def test_mixed_segments_and_one_failing_stress_scenario() -> None:
    good = _scenario({"A": (80, 0.96), "B": (40, 0.96)})
    bad_b = _scenario({"A": (80, 0.96), "B": (70, 0.96)})
    result = gate_b(
        {"base": good, "s1": good, "s2": bad_b},
        segments=["A", "B"],
        baselines=BASELINES,
        stress_scenarios=["s1", "s2"],
    )
    assert result.overall == "mixed"
    assert result.choice() == {"A": "ppo", "B": "base_stock"}
    assert result.segments[1].failed_in == ("s2",)
    d = result.to_dict()
    json.dumps(d)
    assert d["segments"]["B"]["verdict"] == "fail"
    assert d["segments"]["A"]["checks"][0]["passed"] is True


def test_without_stress_ppo_cannot_pass() -> None:
    good = _scenario({"A": (80, 0.96), "B": (60, 0.96)})
    result = gate_b({"base": good}, segments=["A", "B"], baselines=BASELINES)
    assert [s.verdict for s in result.segments] == ["incomplete", "fail"]
    assert result.overall == "incomplete"
    assert result.choice() == {"A": "ss", "B": "base_stock"}
    assert not result.stress_evaluated


def test_nan_never_passes() -> None:
    stats = _scenario({"A": (float("nan"), 0.99), "B": (40, float("nan"))})
    result = gate_b(
        {"base": stats, "s": stats},
        segments=["A", "B"],
        baselines=BASELINES,
        stress_scenarios=["s"],
    )
    assert result.overall == "fail"
    assert result.to_dict()["segments"]["A"]["checks"][0]["candidate_cost"] is None
