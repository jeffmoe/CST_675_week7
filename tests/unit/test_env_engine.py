"""Tests for the vectorised inventory engine (rl_inventory.env.engine)."""

from __future__ import annotations

import logging
import time

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from fixtures import engine_factory as ef
from fixtures.panel_factory import FIRST_DATE, TRAIN_END, split_overrides, synthetic_paths
from rl_inventory.env.engine import (
    AllocationContext,
    EngineError,
    EngineInputs,
    EngineSettings,
    InventoryEngine,
    identity_allocation,
)
from rl_inventory.env.observation import build_feature_spec
from rl_inventory.env.panel import panel_from_paths
from rl_inventory.env.scenario import draw_scenario, history_days

H = 0.25 * (0.76 * 10.0) / 365  # holding cost per unit-day at price 10
LOST = 2.4 + 0.5 * 2.4  # (m + g) per lost unit at price 10, beta 0.5
K = 1.0


# --- hand-computed trace --------------------------------------------------------


def test_hand_computed_five_day_trace() -> None:
    """Lead time 2, no late orders, mu_hat = 2, start with 5 units.

    day  arrive  on-hand  IP  k  q   demand  sales  lost  end
    0    0       5        5   3  1   3       3      0     2
    1    0       2        3   0  0   1       1      0     1
    2    1       2        2   3  4   4       2      2     0
    3    0       0        4   0  0   2       0      2     0
    4    4       4        4   0  0   5       4      1     0
    """
    demand = np.array([[3, 1, 4, 2, 5]])
    eng = ef.engine(ef.inputs(np.full((1, 5), 2.0), fixed_demand=demand), initial_on_hand=5)
    for k in (3, 0, 3, 0, 0):
        eng.observe()
        eng.step(np.array([k]))
    tr = eng.trace
    assert tr.arrivals[:, 0].tolist() == [0, 0, 1, 0, 4]
    assert tr.orders[:, 0].tolist() == [1, 0, 4, 0, 0]
    assert tr.shipped[:, 0].tolist() == [1, 0, 4, 0, 0]
    assert tr.demand[:, 0].tolist() == [3, 1, 4, 2, 5]
    assert tr.sales[:, 0].tolist() == [3, 1, 2, 0, 4]
    assert tr.lost[:, 0].tolist() == [0, 0, 2, 2, 1]
    assert tr.on_hand[:, 0].tolist() == [2, 1, 0, 0, 0]
    np.testing.assert_allclose(tr.holding_cost[:, 0], [2 * H, 1 * H, 0, 0, 0])
    np.testing.assert_allclose(tr.lost_sales_cost[:, 0], [0, 0, 2 * LOST, 2 * LOST, LOST])
    np.testing.assert_allclose(tr.ordering_cost[:, 0], [K, 0, K, 0, 0])
    np.testing.assert_allclose(
        tr.total_cost[:, 0], tr.holding_cost[:, 0] + tr.lost_sales_cost[:, 0] + [K, 0, K, 0, 0]
    )
    assert eng.fill_rate() == pytest.approx(10 / 15)
    assert eng.done


def test_order_rounds_halves_up() -> None:
    eng = ef.engine(ef.inputs(np.full((1, 3), 1.5)), initial_on_hand=0)
    assert eng.order_quantities(np.array([1])).tolist() == [2]  # round(1.5) = 2
    assert eng.order_quantities(np.array([0])).tolist() == [0]


def test_order_subtracts_in_transit() -> None:
    eng = ef.engine(
        ef.inputs(np.full((1, 4), 3.0), fixed_demand=np.zeros((1, 4))), initial_on_hand=0
    )
    eng.step(np.array([4]))  # q = 12, now in transit
    assert eng.pipeline.sum() == 12
    assert eng.order_quantities(np.array([4])).tolist() == [0]
    assert eng.order_quantities(np.array([5])).tolist() == [3]


def test_initial_on_hand_defaults_to_cover_days() -> None:
    eng = ef.engine(ef.inputs(np.full((2, 3), 2.0), mu=np.array([2.0, 0.3])))
    assert eng.on_hand.tolist() == [14, 2]  # round(7 * mu), halves up


# --- properties -----------------------------------------------------------------


@settings(max_examples=40, deadline=None, derandomize=True)
@given(
    n=st.integers(1, 6),
    days=st.integers(3, 25),
    mean=st.floats(0.0, 15.0),
    late_rate=st.floats(0.0, 1.0),
    seed=st.integers(0, 2**16),
    start=st.integers(0, 40),
)
def test_inventory_invariants(
    *, n: int, days: int, mean: float, late_rate: float, seed: int, start: int
) -> None:
    rng = np.random.default_rng(seed)
    forecast = rng.uniform(0, mean, (n, days))
    eng = ef.engine(
        ef.inputs(forecast, mu=np.maximum(forecast.mean(axis=1), 0.05)),
        episode=ef.params(late_rate=late_rate),
        seed=seed,
        initial_on_hand=start,
    )
    previous = np.full(n, start)
    while not eng.done:
        t = eng.day
        actions = rng.integers(0, 22, n)
        actions[rng.random(n) < 0.3] = 0
        mu_hat = eng.inputs.forecast_mean[:, t]
        position = eng.on_hand + eng.pipeline.sum(axis=1)
        result = eng.step(actions)
        tr = eng.trace
        assert (tr.on_hand[t] >= 0).all()
        np.testing.assert_array_equal(tr.on_hand[t], previous + tr.arrivals[t] - tr.sales[t])
        assert (result.orders[actions == 0] == 0).all()
        # An order never lifts the inventory position above 21 days of mu_hat (+1 rounding).
        ordered = result.orders > 0
        assert (position + result.orders <= 21 * mu_hat + 1)[ordered].all()
        assert (result.sales <= result.demand).all()
        np.testing.assert_array_equal(result.lost, result.demand - result.sales)
        previous = tr.on_hand[t]


def test_late_share_converges_to_late_rate() -> None:
    n, days = 2000, 30
    eng = ef.engine(
        ef.inputs(np.full((n, days), 5.0), fixed_demand=np.full((n, days), 5)),
        episode=ef.params(late_rate=0.1),
        seed=11,
    )
    while not eng.done:
        eng.step(np.full(n, 10))
    placed = eng.counters.orders_placed
    assert placed > 40_000
    assert eng.counters.orders_late / placed == pytest.approx(0.1, abs=0.005)


def test_late_orders_arrive_one_or_two_days_late() -> None:
    n = 3000
    eng = ef.engine(
        ef.inputs(np.full((n, 6), 5.0), fixed_demand=np.zeros((n, 6))),
        episode=ef.params(late_rate=0.5),
        initial_on_hand=0,
        seed=2,
    )
    eng.step(np.full(n, 2))  # every pair orders 10 units on day 0
    while not eng.done:
        eng.step(np.zeros(n, dtype=np.int64))
    arrival_day = eng.trace.arrivals.argmax(axis=0)
    assert set(np.unique(arrival_day)) == {2, 3, 4}
    assert (arrival_day == 2).mean() == pytest.approx(0.5, abs=0.03)
    assert eng.trace.arrivals.sum() == 10 * n


# --- reproducibility ------------------------------------------------------------


def run(seed: int) -> np.ndarray:
    eng = ef.engine(ef.inputs(np.full((20, 30), 3.0)), episode=ef.params(late_rate=0.2), seed=seed)
    actions = np.random.default_rng(99)
    while not eng.done:
        eng.step(actions.integers(0, 22, 20))
    return np.stack([eng.trace.demand, eng.trace.on_hand, eng.trace.arrivals])


def test_same_seed_same_trajectory() -> None:
    np.testing.assert_array_equal(run(5), run(5))


def test_different_seeds_differ() -> None:
    assert not np.array_equal(run(5), run(6))


# --- record noise, allocation and observation -----------------------------------


def test_record_noise_changes_the_record_not_the_stock() -> None:
    cfg = ef.config(
        "env.record_noise.enabled=true",
        "env.record_noise.probability=1.0",
        "env.record_noise.max_relative_error=0.5",
    )
    demand = np.full((200, 10), 3)
    eng = ef.engine(
        ef.inputs(np.full((200, 10), 3.0), fixed_demand=demand), cfg=cfg, initial_on_hand=40
    )
    assert (eng.recorded_on_hand != eng.on_hand).any()
    obs = eng.observe()
    on_hand_col = eng.spec.index("on_hand")
    np.testing.assert_allclose(obs[:, on_hand_col], eng.recorded_on_hand / 3.0, rtol=1e-6)
    while not eng.done:
        eng.step(np.zeros(200, dtype=np.int64))
    # Sales follow the true stock: 40 units cover 10 days of 3.
    assert (eng.trace.sales == 3).all()
    assert (eng.trace.on_hand[-1] == 10).all()


def test_record_noise_off_by_default() -> None:
    eng = ef.engine(ef.inputs(np.full((50, 3), 3.0)), initial_on_hand=17)
    np.testing.assert_array_equal(eng.recorded_on_hand, eng.on_hand)


def test_allocation_hook_receives_requests_and_limits_shipments() -> None:
    seen: list[AllocationContext] = []

    def half(requested: np.ndarray, context: AllocationContext) -> np.ndarray:
        seen.append(context)
        return requested // 2

    eng = ef.engine(ef.inputs(np.full((2, 5), 4.0)), initial_on_hand=0, allocate=half)
    eng.step(np.array([5, 3]))
    assert eng.trace.orders[0].tolist() == [20, 12]
    assert eng.trace.shipped[0].tolist() == [10, 6]
    assert eng.pipeline.sum() == 16
    assert eng.last_fill_ratio == pytest.approx(16 / 32)
    assert eng.counters.shortfall_units == 16
    assert seen[0].day == 0
    assert seen[0].warehouse_fill_rate == 1.0
    fill_col = eng.spec.index("warehouse_fill_ratio")
    assert eng.observe()[0, fill_col] == pytest.approx(0.5)


def test_identity_allocation_copies() -> None:
    requested = np.array([1, 2])
    shipped = identity_allocation(requested, None)  # type: ignore[arg-type]
    assert shipped.tolist() == [1, 2]
    assert shipped is not requested


def test_bad_allocation_rejected() -> None:
    eng = ef.engine(
        ef.inputs(np.full((1, 3), 4.0)),
        initial_on_hand=0,
        allocate=lambda q, _: q + 1,
    )
    with pytest.raises(EngineError, match="shipped"):
        eng.step(np.array([3]))


def test_context_carries_what_the_fixed_rules_need() -> None:
    mean = np.tile(np.arange(1.0, 7.0), (6, 1))  # forecast 1, 2, ..., 6 over 6 days
    eng = ef.engine(ef.inputs(mean), initial_on_hand=4)
    eng.pipeline[0, 1] = 3
    ctx = eng.context()
    assert ctx.item_id.tolist() == ["FOODS_1_000"] * 3 + ["FOODS_1_001"] * 3
    assert ctx.max_days_of_cover == 21
    # L = 2: today plus the next two days, 1 + 2 + 3.
    assert ctx.lead_time_demand.tolist() == [6.0] * 6
    assert ctx.position.tolist() == [7, 4, 4, 4, 4, 4]
    assert ctx.cover_limit.tolist() == [14, 17, 17, 17, 17, 17]  # 21 * 1 - IP
    np.testing.assert_array_equal(ctx.recorded_on_hand, eng.recorded_on_hand)


def test_lead_time_demand_repeats_the_last_day_at_the_end() -> None:
    mean = np.tile(np.arange(1.0, 6.0), (1, 1))  # 1..5
    eng = ef.engine(ef.inputs(mean))
    for _ in range(4):
        eng.step(np.array([0]))
    assert eng.lead_time_demand().tolist() == [15.0]  # day 4: 5 + 5 + 5


def test_final_observation_only_at_the_end() -> None:
    eng = ef.engine(ef.inputs(np.full((2, 3), 2.0), fixed_demand=np.full((2, 3), 2)))
    with pytest.raises(EngineError, match="still running"):
        eng.final_observation()
    last = None
    while not eng.done:
        last = eng.observe()
        eng.step(np.array([4, 4]))
    final = eng.final_observation()
    assert final.shape == last.shape  # type: ignore[union-attr]
    on_hand = eng.spec.index("on_hand")
    assert final[0, on_hand] == pytest.approx(eng.on_hand[0] / eng.inputs.mu[0])
    assert not np.array_equal(final, last)


def test_no_smoothing_ships_the_allocation() -> None:
    eng = ef.engine(ef.inputs(np.full((2, 3), 2.0)), initial_on_hand=0)
    result = eng.step(np.array([3, 3]))
    np.testing.assert_array_equal(result.allocated, result.shipped)
    np.testing.assert_array_equal(eng.trace.allocated[0], eng.trace.shipped[0])


def test_on_time_rate_reflects_late_arrivals() -> None:
    n = 400
    eng = ef.engine(
        ef.inputs(np.full((n, 12), 5.0), fixed_demand=np.full((n, 12), 5)),
        episode=ef.params(late_rate=0.4),
        seed=3,
    )
    assert eng.on_time_rate() == pytest.approx(np.full(n, 0.6))  # prior before arrivals
    while not eng.done:
        eng.step(np.full(n, 6))
    rate = eng.on_time_rate()
    assert np.allclose(rate, rate[0])  # one supplier
    assert 0.45 < rate[0] < 0.75


def test_observation_shape_and_bounds() -> None:
    eng = ef.engine(ef.inputs(np.full((4, 3), 2.0), history=2.0))
    obs = eng.observe()
    assert obs.shape == (4, eng.spec.size)
    assert obs.dtype == np.float32
    assert (obs >= eng.spec.low).all()
    assert (obs <= eng.spec.high).all()
    assert obs[0, eng.spec.index("demand_mean_28")] == pytest.approx(1.0)


def test_simulated_demand_feeds_the_trailing_features() -> None:
    eng = ef.engine(ef.inputs(np.full((1, 10), 2.0), fixed_demand=np.full((1, 10), 8), history=2.0))
    for _ in range(7):
        eng.step(np.array([0]))
    assert eng.observe()[0, eng.spec.index("demand_mean_7")] == pytest.approx(4.0)  # 8 / mu 2


# --- fill rates -----------------------------------------------------------------


def test_fill_rates_by_pair_and_store() -> None:
    demand = np.array([[2, 2], [4, 4], [0, 0]])
    eng = ef.engine(ef.inputs(np.full((3, 2), 2.0), fixed_demand=demand), initial_on_hand=[4, 2, 0])
    assert eng.fill_rate() == 1.0  # nothing simulated yet
    eng.step(np.zeros(3, dtype=np.int64))
    eng.step(np.zeros(3, dtype=np.int64))
    np.testing.assert_allclose(eng.fill_rate_by_pair(), [1.0, 0.25, 1.0])
    assert eng.fill_rate_by_store() == {"CA_1": 1.0, "CA_2": 0.25, "TX_1": 1.0}
    assert eng.fill_rate() == pytest.approx(6 / 12)


# --- errors ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "actions", [np.array([22]), np.array([-1]), np.array([1.0]), np.array([1, 2])]
)
def test_invalid_actions_rejected(actions: np.ndarray) -> None:
    eng = ef.engine(ef.inputs(np.full((1, 3), 2.0)))
    with pytest.raises(EngineError, match="actions"):
        eng.step(actions)


def test_stepping_past_the_end_rejected() -> None:
    eng = ef.engine(ef.inputs(np.full((1, 1), 2.0)))
    eng.step(np.array([1]))
    with pytest.raises(EngineError, match="over"):
        eng.step(np.array([1]))
    with pytest.raises(EngineError, match="over"):
        eng.observe()


def test_construction_errors() -> None:
    good = ef.inputs(np.full((1, 3), 2.0))
    with pytest.raises(EngineError, match="pipeline"):
        ef.engine(good, episode=ef.params(base_lead_days=4, late_delay_max_days=2))
    with pytest.raises(EngineError, match="history"):
        ef.engine(ef.inputs(np.full((1, 3), 2.0), history_days=5))
    with pytest.raises(EngineError, match="non-negative"):
        ef.engine(good, initial_on_hand=-1)
    cfg = ef.config()
    spec = build_feature_spec(ef.config("env.lead_time.base_days=3"))
    with pytest.raises(EngineError, match="transit slots"):
        InventoryEngine(
            good, ef.params(), EngineSettings.from_config(cfg), spec, np.random.default_rng(0)
        )


def test_uncalibrated_order_cost_counts_as_zero() -> None:
    assert ef.config().costs.fixed_order_cost is None
    assert EngineSettings.from_config(ef.config()).fixed_order_cost == 0.0
    assert EngineSettings.from_config(ef.config("costs.fixed_order_cost=3")).fixed_order_cost == 3


# --- panel inputs ---------------------------------------------------------------


def test_inputs_from_panel_and_replay() -> None:
    cfg = ef.config(*split_overrides(), "env.episode_length=30")
    panel = panel_from_paths(synthetic_paths(n_pairs=3), FIRST_DATE, TRAIN_END)
    scenario = draw_scenario(panel, cfg, np.random.default_rng(1))
    model = EngineInputs.from_panel(panel, scenario, history_days(cfg))
    replay = EngineInputs.from_panel(panel, scenario, history_days(cfg), "replay")
    s = scenario.start
    assert model.fixed_demand is None
    assert model.n_pairs == 3
    assert model.n_days == 30
    np.testing.assert_array_equal(model.history, panel.demand[:, s - 28 : s])
    assert replay.fixed_demand is not None
    np.testing.assert_array_equal(replay.fixed_demand, panel.demand[:, s : s + 30])
    eng = ef.engine(replay, cfg=cfg)
    while not eng.done:
        eng.step(np.full(3, 7))
    np.testing.assert_array_equal(eng.trace.demand.T, replay.fixed_demand)


def test_inputs_outside_panel_rejected() -> None:
    cfg = ef.config(*split_overrides(), "env.episode_length=30")
    panel = panel_from_paths(synthetic_paths(n_pairs=1), FIRST_DATE, TRAIN_END)
    scenario = draw_scenario(panel, cfg, np.random.default_rng(1), start=10)
    with pytest.raises(EngineError, match="outside the panel"):
        EngineInputs.from_panel(panel, scenario, 28)


# --- benchmark ------------------------------------------------------------------


@pytest.mark.slow
def test_benchmark_steps_per_second(caplog: pytest.LogCaptureFixture) -> None:
    cfg = ef.config(*split_overrides())
    panel = panel_from_paths(synthetic_paths(n_pairs=1000, seed=3), FIRST_DATE, TRAIN_END)
    rng = np.random.default_rng(0)
    scenario = draw_scenario(panel, cfg, rng)
    eng = ef.engine(EngineInputs.from_panel(panel, scenario, history_days(cfg)), cfg=cfg)
    start = time.perf_counter()
    while not eng.done:
        eng.observe()
        eng.step(rng.integers(0, 22, panel.n_pairs))
    seconds = time.perf_counter() - start
    with caplog.at_level(logging.INFO):
        logging.getLogger(__name__).info(
            "1,000 pairs x %d days in %.2f s: %.0f env-steps/s (%.0f pair-steps/s)",
            scenario.length,
            seconds,
            scenario.length / seconds,
            scenario.length * panel.n_pairs / seconds,
        )
    assert eng.done
