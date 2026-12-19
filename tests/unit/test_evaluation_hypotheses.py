"""H1 to H5 on fixed inputs, including failures and unevaluated hypotheses."""

from __future__ import annotations

import json
import math

from rl_inventory.evaluation import hypotheses as hy


def test_statements_are_the_plans() -> None:
    assert set(hy.STATEMENTS) == set(hy.DISPROVED_IF) == set(hy.MEASURED_BY)
    assert hy.DISPROVED_IF["H5"] == "The gap stays the same as or wider than the baseline's"


def test_h1_supported_and_failures() -> None:
    ok = hy.h1(90.0, 0.98, "ss", 100.0, 0.97)
    assert ok.status == "supported"
    assert ok.measured["best_baseline"] == "ss"
    dearer = hy.h1(101.0, 0.99, "ss", 100.0, 0.97)
    assert dearer.status == "not supported"
    assert "costs more" in dearer.reason
    worse = hy.h1(90.0, 0.96, "ss", 100.0, 0.97)
    assert worse.status == "not supported"
    assert "fill rate is lower" in worse.reason
    assert hy.h1(math.nan, 0.9, "ss", 1.0, 0.9).status == "not supported"


def test_h2_cases() -> None:
    tol = 2.0
    assert hy.h2({"slow": 1.0, "medium": 10.0, "fast": 2.0}, tol).status == "supported"
    uniform = hy.h2({"slow": 5.0, "medium": 6.0, "fast": 5.5}, tol)
    assert uniform.status == "not supported"
    assert "uniform" in uniform.reason
    fast = hy.h2({"slow": 1.0, "medium": 3.0, "fast": 9.0}, tol)
    assert fast.reason == "gains are largest for fast sellers"
    losses = hy.h2({"slow": -50.0, "medium": -100.0, "fast": -70.0}, tol)
    assert losses.status == "not supported"
    assert losses.reason == "no velocity class shows a saving"
    assert hy.h2({"medium": 5.0}, tol).status == "not supported"


def test_h3_needs_both_rises_beyond_the_interval() -> None:
    by_floor = {
        0.9: {"worst_store_fill_rate": 0.91, "total_cost": 100.0},
        0.95: {"worst_store_fill_rate": 0.95, "total_cost": 104.0},
    }
    assert hy.h3(by_floor, (0.04, 0.03), (4.0, 1.0)).status == "supported"
    overlap = hy.h3(by_floor, (0.04, 0.03), (4.0, -1.0))
    assert overlap.status == "not supported"
    assert "fill rate rises but cost does not" in overlap.reason
    cost_only = hy.h3(by_floor, (0.0, -0.01), (4.0, 1.0))
    assert "cost rises" in cost_only.reason
    flat = hy.h3(by_floor, (0.0, 0.0), (0.0, 0.0))
    assert "does not bind" in flat.reason
    one_rep = hy.h3(by_floor, (0.04, None), (4.0, None))
    assert one_rep.status == "supported"
    assert one_rep.measured["worst_store_fill_rate_at_0.95"] == 0.95


def test_h4_compares_stress_losses_and_breaches() -> None:
    guarded = {"base_cost": 100.0, "stress_cost": 130.0, "stress_breaches": 1.0}
    base = {"base_cost": 80.0, "stress_cost": 120.0, "stress_breaches": 1.0}
    assert hy.h4(guarded, "ss", base).status == "supported"
    worse = hy.h4({**guarded, "stress_cost": 150.0}, "ss", base)
    assert worse.status == "not supported"
    assert "exceeds" in worse.reason
    breaches = hy.h4({**guarded, "stress_breaches": 3.0}, "ss", base)
    assert "more floor breaches" in breaches.reason
    assert hy.h4({**guarded, "stress_cost": math.nan}, "ss", base).status == "not supported"


def test_h5_needs_a_paired_interval_below_zero() -> None:
    assert hy.h5(0.01, "ss", 0.03, (-0.02, -0.01)).status == "supported"
    overlap = hy.h5(0.0017, "ss", 0.0029, (-0.0012, 0.0005))
    assert overlap.status == "not supported"
    assert "includes 0" in overlap.reason
    assert hy.h5(0.03, "ss", 0.01, (0.02, 0.03)).status == "not supported"
    assert hy.h5(0.01, "ss", 0.03, (-0.02, None)).status == "supported"
    assert hy.h5(math.nan, "ss", 0.03, (math.nan, None)).status == "not supported"
    stores = hy.h5(0.01, "ss", 0.03, (-0.02, -0.01), {"CA_1": {"ppo": 0.01, "ss": 0.02}})
    assert stores.measured["snap_gap.CA_1.ss"] == 0.02


def test_not_evaluated_and_json() -> None:
    h = hy.not_evaluated("H4", "stress scenarios were not run")
    assert h.status == "not evaluated"
    d = hy.h1(math.nan, 0.9, "ss", 1.0, 0.9).to_dict()
    assert d["measured"]["ppo_total_cost"] is None
    json.dumps(d)
