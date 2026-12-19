"""Metric functions on hand-built trajectories, and the replication intervals."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest
from scipy import stats

from rl_inventory.evaluation import metrics as m


def _trajectory(**overrides: Any) -> m.Trajectory:
    """Two days, three pairs: stores A, A, B; FOODS slow, FOODS slow, HOBBIES fast."""
    base: dict[str, Any] = {
        "demand": np.array([[10, 4, 0], [10, 6, 8]]),
        "sales": np.array([[10, 2, 0], [5, 6, 8]]),
        "on_hand": np.array([[20, 0, 6], [10, 4, 2]]),
        "orders": np.array([[0, 5, 0], [3, 0, 0]]),
        "shipped": np.array([[0, 5, 0], [0, 0, 0]]),
        "holding_cost": np.array([[1.0, 0.0, 0.5], [0.5, 0.2, 0.1]]),
        "lost_sales_cost": np.array([[0.0, 2.0, 0.0], [5.0, 0.0, 0.0]]),
        "ordering_cost": np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]),
        "snap": np.array([[True, True, False], [False, False, True]]),
        "store_id": np.array(["A", "A", "B"]),
        "cat_id": np.array(["FOODS", "FOODS", "HOBBIES"]),
        "segment": np.array(["slow", "slow", "fast"]),
        "mu": np.array([10.0, 5.0, 4.0]),
        "unit_price": np.array([1.0, 2.0, 0.5]),
        "floor_breaches": 1,
        "floor_shortfall_events": 2,
        "max_days_of_cover": 3,
    }
    base.update(overrides)
    return m.Trajectory(**base)


def test_fill_rate_and_empty_demand() -> None:
    assert m.fill_rate([10, 0], [5, 0]) == 0.5
    assert m.fill_rate([], []) == 1.0


def test_cost_components_all_and_subset() -> None:
    tr = _trajectory()
    c = m.cost_components(tr)
    assert c["holding_cost"] == pytest.approx(2.3)
    assert c["lost_sales_cost"] == pytest.approx(7.0)
    assert c["ordering_cost"] == pytest.approx(2.0)
    assert c["total_cost"] == pytest.approx(11.3)
    sub = m.cost_components(tr, [2])
    assert sub == pytest.approx(
        {
            "total_cost": 0.6,
            "holding_cost": 0.6,
            "lost_sales_cost": 0.0,
            "ordering_cost": 0.0,
        }
    )


def test_orders_per_pair_week_counts_requests_or_shipments() -> None:
    tr = _trajectory()
    # placed pair-days: (0,1), (1,0) -> 2 over 3 pairs * 2/7 weeks
    assert m.orders_per_pair_week(tr) == pytest.approx(2 / (3 * 2 / 7))
    assert m.orders_per_pair_week(tr, [2]) == 0.0


def test_cumulative_reward_scales_by_mu_times_price() -> None:
    tr = _trajectory()
    per_pair = np.array([1.0 + 6.5, 3.0 + 0.2, 0.5 + 0.1]) / np.array([10.0, 10.0, 2.0])
    assert m.cumulative_reward(tr) == pytest.approx(-per_pair.sum() / 3)


def test_cumulative_reward_ignores_zero_scale() -> None:
    tr = _trajectory(mu=np.array([0.0, 5.0, 4.0]))
    assert math.isfinite(m.cumulative_reward(tr))


def test_days_of_cover_held() -> None:
    tr = _trajectory()
    cover = np.array([[2.0, 0.0, 1.5], [1.0, 0.8, 0.5]])
    assert m.days_of_cover_held(tr) == pytest.approx(cover.mean())
    zero = _trajectory(mu=np.zeros(3))
    assert m.days_of_cover_held(zero) == 0.0


def test_store_metrics_snap_gap() -> None:
    out = m.store_metrics(_trajectory())
    # store A: SNAP day 0 -> 12/14; non-SNAP day 1 -> 11/16
    assert out["store.A.fill_rate"] == pytest.approx(23 / 30)
    assert out["store.A.snap_fill_rate"] == pytest.approx(12 / 14)
    assert out["store.A.non_snap_fill_rate"] == pytest.approx(11 / 16)
    assert out["store.A.snap_gap"] == pytest.approx(12 / 14 - 11 / 16)
    # store B: all demand sold
    assert out["store.B.fill_rate"] == 1.0
    assert out["store.B.snap_gap"] == 0.0


def test_segment_metrics() -> None:
    out = m.segment_metrics(_trajectory())
    assert out["segment.FOODS/slow.total_cost"] == pytest.approx(10.7)
    assert out["segment.FOODS/slow.fill_rate"] == pytest.approx(23 / 30)
    assert out["segment.HOBBIES/fast.fill_rate"] == 1.0
    assert out["segment.HOBBIES/fast.orders_per_pair_week"] == 0.0


def test_entropy_bits() -> None:
    assert m.entropy_bits([5, 5]) == pytest.approx(1.0)
    assert m.entropy_bits([1, 1, 1, 1]) == pytest.approx(2.0)
    assert m.entropy_bits([7, 0, 0]) == 0.0
    assert m.entropy_bits([0, 0]) == 0.0


def test_action_diagnostics_flags_stuck_and_hoarding() -> None:
    stuck = m.action_diagnostics(np.full((4, 2), 3), 3)
    assert stuck["action.entropy_bits"] == 0.0
    assert stuck["action.top_k"] == 3.0
    assert stuck["action.top_share"] == 1.0
    assert stuck["action.share_kmax"] == 1.0
    assert stuck["action.share_k0"] == 0.0
    spread = m.action_diagnostics([0, 1, 2, 3], 3)
    assert spread["action.entropy_bits"] == pytest.approx(2.0)
    assert spread["action.share.00"] == 0.25
    assert spread["action.share_k0"] == 0.25


def test_run_metrics_flat_dict() -> None:
    actions = np.array([[0, 1, 1], [1, 3, 1]])
    fallback = np.array([[False, True, False], [False, False, False]])
    out = m.run_metrics(_trajectory(actions=actions, fallback=fallback))
    assert out["total_cost"] == pytest.approx(11.3)
    assert out["fill_rate"] == pytest.approx(31 / 38)
    assert out["worst_store_fill_rate"] == pytest.approx(23 / 30)
    assert out["floor_breaches"] == 1.0
    assert out["floor_shortfall_events"] == 2.0
    gaps = [abs(12 / 14 - 11 / 16), 0.0]
    assert out["snap_gap_mean_abs"] == pytest.approx(np.mean(gaps))
    assert out["snap_gap_max_abs"] == pytest.approx(max(gaps))
    assert out["snap_fill_rate"] == pytest.approx(20 / 22)
    assert out["non_snap_fill_rate"] == pytest.approx(11 / 16)
    assert out["action.top_k"] == 1.0
    assert out["fallback_share"] == pytest.approx(1 / 6)
    assert "store.B.fill_rate" in out
    assert "segment.FOODS/slow.ordering_cost" in out


def test_run_metrics_without_actions() -> None:
    out = m.run_metrics(_trajectory())
    assert not any(k.startswith("action.") for k in out)
    assert "fallback_share" not in out


def test_cost_saving_pct() -> None:
    assert m.cost_saving_pct(80.0, 100.0) == pytest.approx(20.0)
    assert m.cost_saving_pct(120.0, 100.0) == pytest.approx(-20.0)
    assert m.cost_saving_pct(5.0, 0.0) == 0.0


def test_confidence_interval_matches_t_distribution() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    ci = m.confidence_interval(x, 0.95)
    half = stats.t.ppf(0.975, 4) * np.std(x, ddof=1) / math.sqrt(5)
    assert ci.mean == 3.0
    assert ci.low == pytest.approx(3.0 - half)
    assert ci.high == pytest.approx(3.0 + half)
    assert ci.half_width == pytest.approx(half)
    assert ci.n == 5
    assert not m.confidence_interval([-1.0, 0.0, 2.0], 0.95).excludes_zero()
    assert m.confidence_interval([4.0, 5.0, 6.0], 0.95).excludes_zero()


def test_confidence_interval_single_value_and_errors() -> None:
    ci = m.confidence_interval([2.0], 0.95)
    assert ci.mean == 2.0
    assert math.isnan(ci.low)
    assert math.isnan(ci.high)
    assert ci.to_dict() == {"mean": 2.0, "low": None, "high": None, "n": 1}
    with pytest.raises(ValueError, match="no values"):
        m.confidence_interval([], 0.95)
    with pytest.raises(ValueError, match="level"):
        m.confidence_interval([1.0, 2.0], 1.0)


def test_summarize_keeps_common_keys() -> None:
    runs = [{"a": 1.0, "b": 2.0}, {"a": 3.0}]
    out = m.summarize(runs, 0.9)
    assert set(out) == {"a"}
    assert out["a"].mean == 2.0
    assert m.summarize([], 0.9) == {}


def test_paired_differences_cancel_common_noise() -> None:
    noise = [10.0, -5.0, 30.0, 0.0]
    runs = [{"cost": 100.0 + n} for n in noise]
    ref = [{"cost": 110.0 + n} for n in noise]
    diff = m.paired_differences(runs, ref, 0.95)["cost"]
    assert diff.mean == pytest.approx(-10.0)
    assert diff.low == pytest.approx(-10.0)
    assert diff.high == pytest.approx(-10.0)
    unpaired = m.confidence_interval([r["cost"] for r in runs], 0.95)
    assert unpaired.half_width > 0
    assert m.paired_differences([], [], 0.95) == {}
    with pytest.raises(ValueError, match="same number"):
        m.paired_differences(runs, ref[:2], 0.95)
