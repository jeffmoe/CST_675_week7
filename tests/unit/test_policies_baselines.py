"""Tests for the policy interface and the baseline policies (rl_inventory.policies)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from fixtures import engine_factory as ef
from rl_inventory.env.allocation import WarehouseAllocator
from rl_inventory.env.engine import EngineError, InventoryEngine
from rl_inventory.env.smoothing import SupplierSmoother
from rl_inventory.policies.base import (
    DaysOfCoverPolicy,
    Policy,
    PolicyContext,
    PolicyError,
    days_of_cover_quantities,
    order_up_to,
)
from rl_inventory.policies.baselines import (
    BaseStock,
    CappedBaseStock,
    FallbackPolicy,
    ForecastNewsvendor,
    SsPolicy,
    critical_ratio,
    lead_time_moments,
    nb_sum_quantile,
)


def context(
    ip: list[int],
    *,
    forecast: list[float] | None = None,
    window: np.ndarray | None = None,
    dispersion: np.ndarray | None = None,
    holding: float = 0.01,
    lost_sale: float = 1.0,
) -> PolicyContext:
    n = len(ip)
    mu_hat = np.asarray(forecast or [2.0] * n)
    win = np.tile(mu_hat[:, None], (1, 3)) if window is None else window
    return PolicyContext(
        day=0,
        inventory_position=np.asarray(ip, dtype=np.int64),
        forecast_mean=mu_hat,
        forecast_window=win,
        dispersion_window=np.full(win.shape, 0.2) if dispersion is None else dispersion,
        mu=mu_hat.copy(),
        holding=np.full(n, holding),
        lost_sale=np.full(n, lost_sale),
        fixed_order=1.0,
        lead_time_days=win.shape[1] - 1,
        max_days_of_cover=21,
    )


def test_order_up_to_rounds_halves_up_and_never_negative() -> None:
    assert order_up_to([10.5, 3.0, 7.4], [0, 5, 0]).tolist() == [11, 0, 7]


# --- days of cover ---------------------------------------------------------------------


def test_days_of_cover_policy_by_hand() -> None:
    ctx = context([1, 0, 20], forecast=[2.0, 2.0, 2.5])
    # q = max(0, round(k * mu_hat - IP)): 3 * 2 - 1 = 5; 0; 5 * 2.5 - 20 < 0.
    assert DaysOfCoverPolicy(np.array([3, 0, 5])).act(None, ctx).tolist() == [5, 0, 0]
    assert DaysOfCoverPolicy(4).act(None, ctx).tolist() == [7, 8, 0]


def test_days_of_cover_policy_from_a_function() -> None:
    seen: list[object] = []

    def predict(obs: np.ndarray | None, ctx: PolicyContext) -> np.ndarray:
        seen.append(obs)
        return np.full(ctx.n_slots, 2)

    policy = DaysOfCoverPolicy(predict, uses_observation=True)
    obs = np.zeros((2, 3), dtype=np.float32)
    assert policy.act(obs, context([0, 1])).tolist() == [4, 3]
    assert seen[0] is obs
    assert isinstance(policy, Policy)


@pytest.mark.parametrize(
    ("k", "match"), [(np.array([1.0, 2.0]), "integers"), (np.array([1, 22]), "0..21")]
)
def test_days_of_cover_rejects_bad_actions(k: np.ndarray, match: str) -> None:
    with pytest.raises(PolicyError, match=match):
        DaysOfCoverPolicy(k).act(None, context([0, 0]))


def test_days_of_cover_quantities_checks_shape() -> None:
    with pytest.raises(PolicyError, match="integers"):
        days_of_cover_quantities(np.array([1, 2, 3]), [1.0, 1.0], [0, 0], 21)


# --- classical baselines ---------------------------------------------------------------


def test_base_stock_by_hand() -> None:
    policy = BaseStock([10.0, 10.0, 0.0])
    # IP below, above and at a zero target.
    assert policy.act(None, context([4, 12, 0])).tolist() == [6, 0, 0]
    assert BaseStock.from_days([2.5], [4.0]).target.tolist() == [10.0]
    assert BaseStock(7.0).act(None, context([3, 9])).tolist() == [4, 0]


def test_base_stock_ignores_a_zero_forecast() -> None:
    ctx = context([2, 2], forecast=[0.0, 0.0])
    assert BaseStock([5.0, 1.0]).act(None, ctx).tolist() == [3, 0]


def test_ss_by_hand() -> None:
    policy = SsPolicy([5.0, 5.0, 5.0], [12.0, 12.0, 12.0])
    # IP < s orders up to S; IP == s and IP > S order nothing.
    assert policy.act(None, context([4, 5, 30])).tolist() == [8, 0, 0]
    assert SsPolicy.from_days([1.0], [3.0], [2.0]).reorder_point.tolist() == [2.0]


def test_ss_rejects_s_above_s() -> None:
    with pytest.raises(PolicyError, match="s <= S"):
        SsPolicy([6.0], [5.0])


def test_capped_base_stock_by_hand() -> None:
    policy = CappedBaseStock([20.0, 20.0, 20.0], [3.0, 10.0, 2.4])
    # Cap binds, does not bind, and IP above target.
    assert policy.act(None, context([5, 15, 25])).tolist() == [3, 5, 0]
    assert CappedBaseStock.from_days([5.0], [1.5], [2.0]).cap.tolist() == [3.0]


def test_capped_base_stock_needs_one_cap_per_target() -> None:
    with pytest.raises(PolicyError, match="one cap"):
        CappedBaseStock([1.0, 2.0], [1.0])


@pytest.mark.parametrize("values", [[-1.0], [np.nan], [[1.0]]])
def test_parameters_must_be_finite_non_negative_vectors(values: list[float]) -> None:
    with pytest.raises(PolicyError, match="finite"):
        BaseStock(values)


def test_parameter_count_must_match_slots() -> None:
    with pytest.raises(PolicyError, match="parameter sets"):
        BaseStock([1.0, 2.0]).act(None, context([0, 0, 0]))


# --- newsvendor ------------------------------------------------------------------------


def test_critical_ratio() -> None:
    assert critical_ratio([3.0, 0.0], [1.0, 0.0]).tolist() == [0.75, 0.0]


@pytest.mark.parametrize(
    ("mean", "alpha", "q"), [(4.0, 0.3, 0.9), (0.7, 1.5, 0.5), (12.0, 0.05, 0.99)]
)
def test_single_day_quantile_matches_scipy(mean: float, alpha: float, q: float) -> None:
    r = 1.0 / alpha
    expected = stats.nbinom.ppf(q, r, r / (r + mean))
    got = nb_sum_quantile([[mean]], [[alpha]], [q])
    assert got.tolist() == [int(expected)]


def test_poisson_when_there_is_no_dispersion() -> None:
    got = nb_sum_quantile([[3.0, 2.0]], [[0.0, 0.0]], 0.95)
    assert got.tolist() == [int(stats.poisson.ppf(0.95, 5.0))]


def test_moments_of_the_lead_time_sum() -> None:
    mean, var = lead_time_moments([[2.0, 4.0]], [[0.5, 0.25]])
    assert mean.tolist() == [6.0]
    assert var.tolist() == [2 + 0.5 * 4 + 4 + 0.25 * 16]


def test_moment_matched_sum_is_close_to_monte_carlo() -> None:
    means, alphas = np.array([[3.0, 5.0, 4.0]]), np.array([[0.2, 0.4, 0.3]])
    rng = np.random.default_rng(0)
    r = 1.0 / alphas
    draws = rng.negative_binomial(r, r / (r + means), size=(200_000, 3)).sum(axis=1)
    for q in (0.5, 0.9, 0.99):
        approx = int(nb_sum_quantile(means, alphas, q)[0])
        assert abs(approx - np.quantile(draws, q)) <= 1


def test_newsvendor_by_hand() -> None:
    window = np.array([[4.0], [0.0], [4.0]])
    ctx = context([0, 0, 100], forecast=[4.0, 0.0, 4.0], window=window, lost_sale=3.0, holding=1.0)
    policy = ForecastNewsvendor()
    r = 1 / 0.2
    target = int(stats.nbinom.ppf(0.75, r, r / (r + 4.0)))
    assert policy.targets(ctx).tolist() == [target, 0, target]
    # Zero forecast orders nothing; IP above the target orders nothing.
    assert policy.act(None, ctx).tolist() == [target, 0, 0]


def test_newsvendor_clips_the_ratio() -> None:
    ctx = context([0], forecast=[2.0], window=np.array([[2.0]]), holding=0.0, lost_sale=1.0)
    target = ForecastNewsvendor(max_ratio=0.9).targets(ctx)
    r = 1 / 0.2
    assert target.tolist() == [int(stats.nbinom.ppf(0.9, r, r / (r + 2.0)))]
    with pytest.raises(PolicyError, match="max_ratio"):
        ForecastNewsvendor(max_ratio=1.0)


def test_fallback_is_the_tuned_base_stock() -> None:
    table = pd.DataFrame(
        {
            "policy": ["base_stock", "base_stock", "ss"],
            "store_id": ["CA_1", "CA_2", "CA_1"],
            "item_id": ["A", "A", "A"],
            "target": [8.0, 3.0, 99.0],
        }
    )
    fallback = FallbackPolicy.from_table(table, ["CA_2", "CA_1"], ["A", "A"])
    assert isinstance(fallback, BaseStock)
    assert fallback.target.tolist() == [3.0, 8.0]
    assert fallback.act(None, context([1, 1])).tolist() == [2, 7]
    with pytest.raises(PolicyError, match="no tuned"):
        FallbackPolicy.from_table(table, ["TX_1"], ["A"])


# --- the engine entry point ------------------------------------------------------------


def test_quantities_and_days_of_cover_share_the_rules() -> None:
    mean = np.full((6, 30), 3.0)

    def build() -> InventoryEngine:
        return ef.engine(
            ef.inputs(mean),
            episode=ef.params(warehouse_fill_rate=0.8, late_rate=0.3),
            seed=4,
            allocate=WarehouseAllocator(0.9),
            smooth=SupplierSmoother.from_config(ef.config()),
        )

    a, b = build(), build()
    rng = np.random.default_rng(1)
    while not a.done:
        k = rng.integers(0, 22, 6)
        a.step(k)
        b.step_quantities(DaysOfCoverPolicy(k).act(None, b.policy_context()))
    for field in ("orders", "allocated", "shipped", "demand", "sales"):
        np.testing.assert_array_equal(getattr(a.trace, field), getattr(b.trace, field))
    assert np.any(a.trace.allocated < a.trace.orders)


@pytest.mark.parametrize("q", [np.array([1, -1]), np.array([1.0, 2.0]), np.array([1, 2, 3])])
def test_step_quantities_rejects_bad_requests(q: np.ndarray) -> None:
    eng = ef.engine(ef.inputs(np.full((2, 3), 1.0)))
    with pytest.raises(EngineError, match="quantities"):
        eng.step_quantities(q)


def test_step_quantities_after_the_end() -> None:
    eng = ef.engine(ef.inputs(np.full((1, 1), 1.0)))
    eng.step_quantities(np.array([0]))
    with pytest.raises(EngineError, match="over"):
        eng.step_quantities(np.array([0]))


def test_policy_context_from_the_engine() -> None:
    mean = np.tile(np.arange(1.0, 6.0), (2, 1))
    eng = ef.engine(ef.inputs(mean, price=10.0), initial_on_hand=5, fixed_order_cost=2.0)
    eng.pipeline[1, 0] = 4
    ctx = eng.policy_context()
    assert ctx.inventory_position.tolist() == [5, 9]
    assert ctx.forecast_window.tolist() == [[1.0, 2.0, 3.0]] * 2
    assert ctx.lead_time_forecast.tolist() == [6.0, 6.0]
    assert ctx.dispersion_window.shape == (2, 3)
    assert ctx.lead_time_days == 2
    assert ctx.fixed_order == 2.0
    np.testing.assert_allclose(ctx.lost_sale, eng.rates.lost_sale)
    np.testing.assert_allclose(ctx.holding, eng.rates.holding)


def test_fixed_delays_set_lead_times() -> None:
    inputs = ef.inputs(np.full((2, 6), 1.0))
    delay = np.zeros((2, 6), dtype=np.int64)
    delay[1, 0] = 2
    eng = ef.engine(dataclasses.replace(inputs, fixed_delay=delay), initial_on_hand=0)
    eng.step_quantities(np.array([5, 5]))
    assert eng.pipeline[0].tolist()[:5] == [5, 0, 0, 0, 0]  # lead time 2: arrives tomorrow
    assert eng.pipeline[1].tolist()[:5] == [0, 0, 5, 0, 0]  # lead time 2 + 2: in 3 days
    assert eng.counters.orders_late == 1
    bad = dataclasses.replace(inputs, fixed_delay=np.full((2, 6), 9))
    with pytest.raises(EngineError, match="fixed delays"):
        ef.engine(bad)
