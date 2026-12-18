"""Tests for warehouse allocation with store floors (rl_inventory.env.allocation)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fixtures import engine_factory as ef
from rl_inventory.env.allocation import (
    FloorShortfall,
    WarehouseAllocator,
    allocate_groups,
    largest_remainder,
    store_floors,
)
from rl_inventory.env.engine import AllocationContext


def context(
    n: int,
    *,
    fill: float = 0.95,
    items: list[str] | None = None,
    on_hand: list[int] | None = None,
    lead_time_demand: list[float] | None = None,
    forecast: list[float] | None = None,
    day: int = 4,
) -> AllocationContext:
    """A context for ``n`` pairs, one item at ``n`` stores by default, nothing in transit."""
    held = np.asarray(on_hand or [0] * n, dtype=np.int64)
    return AllocationContext(
        day=day,
        on_hand=held,
        pipeline=np.zeros((n, 5), dtype=np.int64),
        forecast_mean=np.asarray(forecast or [1.0] * n),
        store_id=np.asarray([f"S{i}" for i in range(n)]),
        supplier_id=np.asarray(["V"] * n),
        warehouse_fill_rate=fill,
        recorded_on_hand=held.copy(),
        item_id=np.asarray(items or ["A"] * n),
        lead_time_demand=np.asarray(lead_time_demand or [0.0] * n),
        max_days_of_cover=21,
    )


def ints(*values: int) -> np.ndarray:
    return np.asarray(values, dtype=np.int64)


# --- the three regimes, by hand -------------------------------------------------------


def test_enough_stock_ships_every_request() -> None:
    shipped, shortfall = allocate_groups(ints(10, 5, 0), ints(6, 2, 0), ints(0, 0, 0), 1.0)
    assert shipped.tolist() == [10, 5, 0]
    assert shortfall.tolist() == [0]


def test_floors_fit_then_the_rest_follows_the_remaining_request() -> None:
    # C = 0.8 * 20 = 16; floors 8; 8 spare units over q - f = [4, 4, 4]:
    # 8 * 4 / 12 = 2.67 each, so [6+2, 2+2, 0+2] = 14 and the 2 leftover units go to the
    # first two pairs (equal remainders break by position).
    shipped, shortfall = allocate_groups(ints(10, 6, 4), ints(6, 2, 0), ints(0, 0, 0), 0.8)
    assert shipped.tolist() == [9, 5, 2]
    assert shortfall.tolist() == [0]


def test_floors_fit_with_uneven_remaining_requests() -> None:
    # C = 0.5 * 20 = 10; floors [2, 0, 0]; 8 spare over q - f = [8, 6, 4] (sum 18):
    # 3.56, 2.67, 1.78 -> base [2+3, 2, 1] = 8; remainders .56, .67, .78 -> pairs 3, 2.
    shipped, _ = allocate_groups(ints(10, 6, 4), ints(2, 0, 0), ints(0, 0, 0), 0.5)
    assert shipped.tolist() == [5, 3, 2]


def test_floors_do_not_fit_and_are_scaled_down() -> None:
    # C = 0.5 * 20 = 10 < sum f = 12: 10 * [6, 3, 3] / 12 = [5, 2.5, 2.5] -> [5, 3, 2].
    shipped, shortfall = allocate_groups(ints(10, 6, 4), ints(6, 3, 3), ints(0, 0, 0), 0.5)
    assert shipped.tolist() == [5, 3, 2]
    assert shortfall.tolist() == [2]


def test_formula_of_the_plan_is_followed_before_rounding() -> None:
    q, f = ints(12, 7, 30, 1), ints(3, 7, 10, 0)
    fill = 0.7
    c = math.floor(fill * q.sum())
    exact = f + (c - f.sum()) * (q - f) / (q - f).sum()
    shipped, _ = allocate_groups(q, f, np.zeros(4, dtype=np.int64), fill)
    assert np.all(np.abs(shipped - exact) < 1)
    assert shipped.sum() == c


def test_capacity_is_floored_without_float_error() -> None:
    shipped, _ = allocate_groups(ints(20), ints(0), ints(0), 0.95)
    assert shipped.tolist() == [19]


def test_items_are_allocated_separately() -> None:
    q, f = ints(10, 10, 4, 4), ints(0, 0, 4, 4)
    shipped, shortfall = allocate_groups(q, f, ints(0, 0, 1, 1), 0.5)
    assert shipped.tolist() == [5, 5, 2, 2]
    assert shortfall.tolist() == [0, 4]


def test_no_requests_ship_nothing() -> None:
    shipped, shortfall = allocate_groups(ints(0, 0), ints(0, 0), ints(0, 0), 0.9)
    assert shipped.tolist() == [0, 0]
    assert shortfall.tolist() == [0]


@pytest.mark.parametrize(
    ("q", "f", "fill"),
    [((5,), (6,), 1.0), ((-1,), (0,), 1.0), ((5,), (-1,), 1.0), ((5,), (1,), -0.1)],
)
def test_invalid_inputs_raise(q: tuple[int], f: tuple[int], fill: float) -> None:
    with pytest.raises(ValueError, match="floors"):
        allocate_groups(ints(*q), ints(*f), ints(0), fill)


# --- properties -----------------------------------------------------------------------

requests = st.lists(st.integers(0, 60), min_size=1, max_size=12)


@st.composite
def cases(draw: st.DrawFn) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    q = np.asarray(draw(requests), dtype=np.int64)
    f = np.asarray([draw(st.integers(0, int(v))) for v in q], dtype=np.int64)
    groups = np.asarray([draw(st.integers(0, 2)) for _ in q], dtype=np.int64)
    fill = draw(st.floats(0.0, 1.3, allow_nan=False))
    return q, f, groups, fill


@settings(max_examples=300, deadline=None)
@given(cases())
def test_allocation_properties(case: tuple[np.ndarray, np.ndarray, np.ndarray, float]) -> None:
    q, f, groups, fill = case
    shipped, shortfall = allocate_groups(q, f, groups, fill)
    assert shipped.dtype == np.int64
    assert np.all(shipped >= 0)
    assert np.all(shipped <= q)
    for g in np.unique(groups):
        rows = groups == g
        total_q, total_f = int(q[rows].sum()), int(f[rows].sum())
        capacity = math.floor(fill * total_q + 1e-9)
        assert shipped[rows].sum() == min(capacity, total_q)
        if capacity >= total_f:
            assert np.all(shipped[rows] >= f[rows])
            assert shortfall[g] == 0
        else:
            assert np.all(shipped[rows] <= f[rows])
            assert shortfall[g] == total_f - capacity


@settings(max_examples=200, deadline=None)
@given(
    st.integers(0, 200),
    st.lists(st.floats(0.0, 10.0, allow_nan=False), min_size=1, max_size=8),
    st.lists(st.integers(0, 40), min_size=8, max_size=8),
)
def test_largest_remainder_properties(total: int, weights: list[float], caps: list[int]) -> None:
    cap = np.asarray(caps[: len(weights)], dtype=np.int64)
    out = largest_remainder(total, weights, cap)
    assert out.sum() == min(total, int(cap.sum()))
    assert np.all(out >= 0)
    assert np.all(out <= cap)


def test_largest_remainder_by_hand() -> None:
    assert largest_remainder(10, [3, 1], [100, 100]).tolist() == [8, 2]  # 7.5 / 2.5
    assert largest_remainder(10, [3, 1], [5, 100]).tolist() == [5, 5]  # cap re-split
    assert largest_remainder(3, [0, 0, 0], [5, 5, 5]).tolist() == [1, 1, 1]  # even
    assert largest_remainder(4, [1, 0], [2, 9]).tolist() == [2, 2]  # zero weight last
    assert largest_remainder(9, [1, 1], [2, 3]).tolist() == [2, 3]  # more than fits
    assert largest_remainder(-3, [1], [5]).tolist() == [0]


# --- floors and the engine hook -------------------------------------------------------


def test_store_floor_follows_the_plan() -> None:
    # f = min(q, max(0, round(0.9 * D - IP))): 0.9 * 20 - 5 = 13; 0.9 * 10 - 12 < 0;
    # 0.9 * 50 - 0 = 45 > q = 30.
    ctx = context(3, on_hand=[5, 12, 0], lead_time_demand=[20.0, 10.0, 50.0])
    assert store_floors(ints(40, 8, 30), ctx, 0.9).tolist() == [13, 0, 30]


def test_store_floor_counts_stock_in_transit() -> None:
    ctx = context(1, lead_time_demand=[20.0])
    ctx.pipeline[0, 1] = 6
    assert store_floors(ints(40), ctx, 0.9).tolist() == [12]


def test_allocator_logs_a_shortfall_per_item() -> None:
    allocator = WarehouseAllocator(floor=0.9)
    ctx = context(
        4,
        fill=0.5,
        items=["A", "A", "B", "B"],
        lead_time_demand=[10.0, 10.0, 2.0, 2.0],
        day=7,
    )
    shipped = allocator(ints(10, 10, 4, 4), ctx)
    # Item A: floors [9, 9] > C = 10 -> [5, 5]. Item B: floors [2, 2] <= C = 4 -> [2, 2].
    assert shipped.tolist() == [5, 5, 2, 2]
    assert allocator.last_floors.tolist() == [9, 9, 2, 2]
    assert allocator.events == [
        FloorShortfall(item_id="A", day=7, shortfall_units=8, floor_units=18, capacity_units=10)
    ]
    allocator.reset()
    assert allocator.events == []


def test_allocator_rejects_a_bad_floor() -> None:
    with pytest.raises(ValueError, match="floor"):
        WarehouseAllocator(floor=1.5)


def test_allocator_in_the_engine_limits_shipments() -> None:
    mean = np.full((6, 10), 4.0)
    allocator = WarehouseAllocator(floor=0.9)
    eng = ef.engine(
        ef.inputs(mean, fixed_demand=np.full((6, 10), 4)),
        episode=ef.params(warehouse_fill_rate=0.8),
        allocate=allocator,
        initial_on_hand=0,
    )
    result = eng.step(np.full(6, 10))
    # Two items at three stores; each requests 40 per store, 120 per item; C = 96.
    assert result.orders.tolist() == [40] * 6
    assert result.allocated.sum() == 2 * 96
    assert np.array_equal(result.shipped, result.allocated)
    assert eng.trace.allocated[0].tolist() == result.allocated.tolist()
    assert eng.last_fill_ratio == pytest.approx(0.8)
    # D_hat over L + 1 = 3 days is 12 per pair: the floor round(0.9 * 12) = 11 is met.
    assert np.all(result.allocated >= 11)
