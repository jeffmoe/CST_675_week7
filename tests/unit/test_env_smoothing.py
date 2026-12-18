"""Tests for supplier order smoothing (rl_inventory.env.smoothing)."""

from __future__ import annotations

import numpy as np
import pytest

from fixtures import engine_factory as ef
from rl_inventory.env.engine import AllocationContext, EngineError
from rl_inventory.env.smoothing import FloorBreach, SupplierSmoother


def context(
    n: int = 2,
    *,
    suppliers: list[str] | None = None,
    forecast: list[float] | None = None,
    on_hand: list[int] | None = None,
    lead_time_demand: list[float] | None = None,
    day: int = 0,
) -> AllocationContext:
    """A context with plenty of cover room and no floor pressure by default."""
    held = np.asarray(on_hand or [0] * n, dtype=np.int64)
    return AllocationContext(
        day=day,
        on_hand=held,
        pipeline=np.zeros((n, 5), dtype=np.int64),
        forecast_mean=np.asarray(forecast or [100.0] * n),
        store_id=np.asarray([f"S{i}" for i in range(n)]),
        supplier_id=np.asarray(suppliers or ["V"] * n),
        warehouse_fill_rate=1.0,
        recorded_on_hand=held.copy(),
        item_id=np.asarray([f"I{i}" for i in range(n)]),
        lead_time_demand=np.asarray(lead_time_demand or [0.0] * n),
        max_days_of_cover=21,
    )


def smoother(cap: float | None = 0.25, **kwargs: object) -> SupplierSmoother:
    return SupplierSmoother(cap=cap, window_days=7, warmup_days=14, floor=0.9, **kwargs)  # type: ignore[arg-type]


def ints(*values: int) -> np.ndarray:
    return np.asarray(values, dtype=np.int64)


def warm_up(sm: SupplierSmoother, per_day: np.ndarray, ctx: AllocationContext) -> None:
    """Feed 14 days of identical shipments."""
    for _ in range(14):
        out = sm(per_day, per_day, ctx)
        assert np.array_equal(out, per_day)


def test_no_cap_during_warm_up() -> None:
    sm = smoother()
    ctx = context()
    for day in range(14):
        big = ints(50, 50) * (1 + 9 * (day % 2))  # swings far outside any band
        assert np.array_equal(sm(big, big, ctx), big)
    assert sm.days_seen == 14
    assert sm.bands() is not None


def test_upper_band_scales_orders_down_in_proportion() -> None:
    sm = smoother()
    ctx = context()
    warm_up(sm, ints(50, 50), ctx)
    # Q_prev = 700, P6 = 600: today's total may be at most 1.25 * 700 - 600 = 275.
    out = sm(ints(300, 100), ints(300, 100), ctx)
    # 275 * [3/4, 1/4] = [206.25, 68.75] -> [206, 69].
    assert out.tolist() == [206, 69]
    assert sm.totals.cut == 125
    assert sm.totals.upper_days == 1


def test_inside_the_band_nothing_changes() -> None:
    sm = smoother()
    ctx = context()
    warm_up(sm, ints(50, 50), ctx)
    assert sm(ints(140, 100), ints(140, 100), ctx).tolist() == [140, 100]


def test_lower_band_spreads_the_drop_over_the_next_week() -> None:
    sm = smoother()
    ctx = context(forecast=[300.0, 100.0])
    warm_up(sm, ints(50, 50), ctx)
    zero = ints(0, 0)
    first = sm(zero, zero, ctx)  # rolling 600 >= 0.75 * 700 = 525: fine
    assert first.tolist() == [0, 0]
    added = []
    for _ in range(7):
        out = sm(zero, zero, ctx)
        added.append(int(out.sum()))
        if len(added) == 1:
            # Shortfall 525 - 500 = 25 over 7 days: today ceil(25 / 7) = 4, split 3:1
            # by forecast demand.
            assert out.tolist() == [3, 1]
    assert added == [4, 4, 4, 4, 3, 3, 3]
    assert sm.totals.added == 25
    assert sm.totals.lower_plans == 1


def test_lower_band_never_exceeds_the_cover_limit() -> None:
    sm = smoother()
    # Pair 0 already holds 21 days of cover; pair 1 has room for 2 units only.
    ctx = context(forecast=[1.0, 1.0], on_hand=[21, 19])
    warm_up(sm, ints(50, 50), ctx)
    sm(ints(0, 0), ints(0, 0), ctx)
    out = sm(ints(0, 0), ints(0, 0), ctx)
    assert out.tolist() == [0, 2]
    assert sm.totals.unplaced == 2  # 4 due, 2 placed


def test_cap_lifted_supplier_is_not_capped() -> None:
    sm = smoother(cap_lifted=["V"])
    ctx = context(suppliers=["V", "W"])
    warm_up(sm, ints(50, 50), ctx)
    out = sm(ints(400, 400), ints(400, 400), ctx)
    assert out[0] == 400  # lifted
    assert out[1] == 137  # still capped: 1.25 * 350 - 300
    sm.cap_lifted.clear()
    sm2 = sm(ints(400, 50), ints(400, 50), ctx)
    assert sm2[0] < 400


def test_no_cap_config_disables_the_band() -> None:
    sm = SupplierSmoother.from_config(ef.config("env.smoothing.enabled=false"))
    assert sm.cap is None
    ctx = context()
    warm_up(sm, ints(50, 50), ctx)
    assert sm(ints(900, 900), ints(900, 900), ctx).tolist() == [900, 900]
    assert sm.bands() is None


def test_from_config_reads_the_base_case() -> None:
    sm = SupplierSmoother.from_config(ef.config(), cap_lifted=["X"])
    assert (sm.cap, sm.window_days, sm.warmup_days, sm.floor) == (0.25, 7, 14, 0.9)
    assert sm.cap_lifted == {"X"}


def test_suppliers_are_smoothed_separately() -> None:
    sm = smoother()
    ctx = context(4, suppliers=["V", "V", "W", "W"])
    warm_up(sm, ints(50, 50, 10, 10), ctx)
    out = sm(ints(300, 100, 10, 10), ints(300, 100, 10, 10), ctx)
    assert out.tolist() == [206, 69, 10, 10]


def test_scaling_below_the_floor_logs_a_breach() -> None:
    sm = smoother()
    ctx = context(lead_time_demand=[1000.0, 1000.0], day=14)
    warm_up(sm, ints(50, 50), context())
    out = sm(ints(300, 100), ints(300, 100), ctx)
    assert out.tolist() == [206, 69]
    # Floors are min(q, round(0.9 * 1000)) = q, so both pairs are pushed below them.
    assert sm.events == [
        FloorBreach("I0", "S0", "V", 14, 300, 300, 206),
        FloorBreach("I1", "S1", "V", 14, 100, 100, 69),
    ]


def test_invalid_settings_raise() -> None:
    with pytest.raises(ValueError, match="cap"):
        SupplierSmoother(cap=-0.1, window_days=7, warmup_days=14, floor=0.9)
    with pytest.raises(ValueError, match="warmup"):
        SupplierSmoother(cap=0.25, window_days=7, warmup_days=10, floor=0.9)


def test_config_rejects_a_short_warm_up() -> None:
    with pytest.raises(ValueError, match="warmup_days"):
        ef.config("env.smoothing.warmup_days=5")


def test_no_band_after_a_window_without_orders() -> None:
    sm = smoother()
    ctx = context()
    warm_up(sm, ints(0, 0), ctx)
    assert sm(ints(80, 20), ints(80, 20), ctx).tolist() == [80, 20]
    assert sm.totals.cut == 0


def test_window_of_one_day() -> None:
    sm = SupplierSmoother(cap=0.5, window_days=1, warmup_days=1, floor=0.9)
    ctx = context(1)
    assert sm(ints(10), ints(10), ctx).tolist() == [10]
    assert sm(ints(40), ints(40), ctx).tolist() == [15]  # at most 1.5 * 10


# --- in the engine --------------------------------------------------------------------


def test_engine_runs_smoothing_after_allocation() -> None:
    mean = np.full((3, 40), 2.0)
    sm = smoother()
    eng = ef.engine(ef.inputs(mean, fixed_demand=np.full((3, 40), 2)), smooth=sm)
    for day in range(40):
        k = 3 if day < 20 else 12
        eng.step(np.full(3, k))
    assert sm.days_seen == 40
    shipped = eng.trace.shipped.sum(axis=1)
    for t in range(14, 40):
        prev = shipped[t - 13 : t - 6].sum()
        # Only today's units can be cut: the band holds, or today ships nothing.
        assert shipped[t - 6 : t + 1].sum() <= 1.25 * prev + 1e-9 or shipped[t] == 0
    assert sm.totals.cut > 0


def test_engine_rejects_smoothing_above_the_cover_limit() -> None:
    def too_much(
        allocated: np.ndarray, requested: np.ndarray, ctx: AllocationContext
    ) -> np.ndarray:
        del requested
        return allocated + ctx.cover_limit + 1

    eng = ef.engine(ef.inputs(np.full((2, 5), 1.0)), smooth=too_much)
    with pytest.raises(EngineError, match="smoothing"):
        eng.step(np.full(2, 5))


def test_engine_charges_an_order_shipped_by_smoothing() -> None:
    def top_up(allocated: np.ndarray, requested: np.ndarray, ctx: AllocationContext) -> np.ndarray:
        del requested, ctx
        return allocated + 1

    eng = ef.engine(ef.inputs(np.full((1, 5), 1.0)), smooth=top_up, fixed_order_cost=2.0)
    result = eng.step(np.zeros(1, dtype=np.int64))  # k = 0: nothing requested
    assert result.orders.tolist() == [0]
    assert result.shipped.tolist() == [1]
    assert result.cost.ordering.tolist() == [2.0]
