"""Tests for the shared-policy VecEnv (rl_inventory.env.coupled_env)."""

from __future__ import annotations

import logging

import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import VecMonitor, VecNormalize

from fixtures import engine_factory as ef
from fixtures.panel_factory import (
    FIRST_DATE,
    TRAIN_END,
    grid_paths,
    split_overrides,
    synthetic_paths,
)
from rl_inventory.env.coupled_env import SharedPolicyVecEnv, grid_order
from rl_inventory.env.engine import EngineError
from rl_inventory.env.metrics import floor_proxy_report
from rl_inventory.env.panel import PairPanel, panel_from_paths

logger = logging.getLogger(__name__)

N_ITEMS, N_STORES, N_WORLDS, DAYS = 3, 2, 2, 12
METRIC_KEYS = {
    "days",
    "total_cost",
    "holding_cost",
    "lost_sales_cost",
    "ordering_cost",
    "fill_rate",
    "fill_rate_by_store",
    "worst_store",
    "worst_store_fill_rate",
    "floor",
    "stores_below_floor",
    "floor_breaches",
    "floor_shortfall_events",
    "floor_shortfall_units",
    "orders_per_pair_week",
    "snap_fill_rate",
    "non_snap_fill_rate",
    "snap_fill_rate_by_store",
    "smoothing_units_cut",
    "smoothing_units_added",
    "warehouse_fill_rate",
    "start_date",
    "shock",
}


@pytest.fixture(scope="module")
def panel() -> PairPanel:
    return panel_from_paths(grid_paths(N_ITEMS, N_STORES), FIRST_DATE, TRAIN_END)


def make(panel: PairPanel, *extra: str, **kwargs: object) -> SharedPolicyVecEnv:
    cfg = ef.config(*split_overrides(), f"env.episode_length={DAYS}", *extra)
    return SharedPolicyVecEnv(panel, cfg, N_WORLDS, **kwargs)  # type: ignore[arg-type]


def run(env: SharedPolicyVecEnv, days: int, k: int = 5) -> list[tuple]:
    out = []
    for _ in range(days):
        env.step_async(np.full(env.num_envs, k))
        out.append(env.step_wait())
    return out


def test_spaces_shapes_and_dtypes(panel: PairPanel) -> None:
    env = make(panel)
    assert env.num_envs == N_WORLDS * N_ITEMS * N_STORES
    assert (env.n_items, env.n_stores, env.n_pairs) == (N_ITEMS, N_STORES, 6)
    assert isinstance(env.action_space, spaces.Discrete)
    assert env.action_space.n == 22
    assert env.observation_space.shape == (env.feature_spec.size,)
    obs = env.reset()
    assert isinstance(obs, np.ndarray)
    assert obs.shape == (env.num_envs, env.feature_spec.size)
    assert obs.dtype == np.float32
    assert all(env.observation_space.contains(row) for row in obs)
    env.step_async(np.full(env.num_envs, 4, dtype=np.int64))
    obs, rewards, dones, infos = env.step_wait()
    assert obs.dtype == np.float32
    assert rewards.shape == (env.num_envs,)
    assert rewards.dtype == np.float32
    assert dones.dtype == bool
    assert not dones.any()
    assert len(infos) == env.num_envs
    assert infos[env.n_pairs]["world"] == 1


def test_slots_are_ordered_item_then_store(panel: PairPanel) -> None:
    env = make(panel)
    assert env.slot(1, 2, 1) == 6 + 2 * 2 + 1
    items, stores = env.item_ids, env.store_ids
    assert list(zip(items, stores, strict=True)) == sorted(zip(items, stores, strict=True))
    assert env.reset_infos[0] == {}


def test_reset_is_deterministic_under_a_seed(panel: PairPanel) -> None:
    a, b = make(panel, seed=11), make(panel, seed=11)
    assert np.array_equal(a.reset(), b.reset())
    ra, rb = run(a, 5), run(b, 5)
    for (oa, wa, *_), (ob, wb, *_) in zip(ra, rb, strict=True):
        assert np.array_equal(oa, ob)
        assert np.array_equal(wa, wb)
    a.seed(3)
    b.seed(3)
    assert np.array_equal(a.reset(), b.reset())
    assert a.reset_infos == b.reset_infos


def test_different_seeds_give_different_worlds(panel: PairPanel) -> None:
    a, b = make(panel, seed=1), make(panel, seed=2)
    a.reset()
    b.reset()
    params = [w.scenario.params for w in a.worlds + b.worlds if w.scenario is not None]
    assert len(set(params)) == 2 * N_WORLDS


def test_seed_returns_one_seed_per_slot(panel: PairPanel) -> None:
    env = make(panel)
    assert env.seed(9) == [9] * env.num_envs
    assert len(env.seed()) == env.num_envs


def test_worlds_differ_within_one_env(panel: PairPanel) -> None:
    env = make(panel)
    env.reset()
    first, second = (w.scenario for w in env.worlds)
    assert first is not None
    assert second is not None
    assert first.params != second.params


def test_reward_is_scaled_cost(panel: PairPanel) -> None:
    env = make(panel, "costs.fixed_order_cost=1.0")
    env.reset()
    ((_, rewards, _, _),) = run(env, 1)
    world = env.worlds[0]
    cost = world.engine.trace.total_cost[0]
    scale = world.panel.mu * world.panel.unit_price
    assert np.allclose(rewards[: env.n_pairs], -cost / scale, rtol=1e-6)


def test_episode_boundary_terminal_observation_and_auto_reset(panel: PairPanel) -> None:
    env = make(panel, randomize=True)
    env.reset()
    before = [w.engine for w in env.worlds]
    steps = run(env, DAYS)
    for _, _, dones, infos in steps[:-1]:
        assert not dones.any()
        assert all("terminal_observation" not in i for i in infos)
    obs, _, dones, infos = steps[-1]
    assert dones.all()
    for slot, info in enumerate(infos):
        assert info["TimeLimit.truncated"] is True
        terminal = info["terminal_observation"]
        assert terminal.shape == (env.feature_spec.size,)
        assert terminal.dtype == np.float32
        assert env.observation_space.contains(terminal)
        w, j = divmod(slot, env.n_pairs)
        assert np.array_equal(terminal, before[w].final_observation()[j])
    for w, world in enumerate(env.worlds):
        assert world.episodes == 2
        assert world.engine is not before[w]
        assert world.engine.day == 0
        rows = slice(w * env.n_pairs, (w + 1) * env.n_pairs)
        assert np.array_equal(obs[rows], world.engine.observe())
    # The new episode keeps running.
    _, _, dones, _ = run(env, 1)[0]
    assert not dones.any()


def test_world_metrics_at_episode_end(panel: PairPanel) -> None:
    env = make(panel)
    env.reset()
    _, _, _, infos = run(env, DAYS)[-1]
    for w in range(N_WORLDS):
        world_infos = infos[w * env.n_pairs : (w + 1) * env.n_pairs]
        assert "world_metrics" in world_infos[0]
        assert all("world_metrics" not in i for i in world_infos[1:])
        metrics = world_infos[0]["world_metrics"]
        assert set(metrics) == METRIC_KEYS
        assert metrics["days"] == DAYS
        assert set(metrics["fill_rate_by_store"]) == set(env.store_ids)
        assert metrics["worst_store_fill_rate"] == min(metrics["fill_rate_by_store"].values())
        parts = metrics["holding_cost"] + metrics["lost_sales_cost"] + metrics["ordering_cost"]
        assert metrics["total_cost"] == pytest.approx(parts)
        assert 0 <= metrics["snap_fill_rate"] <= 1
        assert 0 <= metrics["non_snap_fill_rate"] <= 1
        assert metrics["orders_per_pair_week"] >= 0


def test_floor_proxy_over_a_simulated_year(panel: PairPanel) -> None:
    """Plan 2.7: realized per-store fill rate against the configured floor."""
    cfg = ef.config(*split_overrides())
    env = SharedPolicyVecEnv(panel, cfg, 1, seed=20261209, randomize=False, shocks=False)
    env.reset()
    world = env.worlds[0]
    days = cfg.env.episode_length
    for _ in range(days - 1):
        env.step_async(np.full(env.num_envs, 3))  # cover the lead time plus one day
        env.step_wait()
    engine = world.engine
    by_store = engine.fill_rate_by_store()
    report = floor_proxy_report(by_store, cfg.env.floor)
    demand = engine.trace.demand[: engine.day]
    sales = engine.trace.sales[: engine.day]
    for row in report:
        cols = engine.inputs.store_id == row.store_id
        expected = sales[:, cols].sum() / demand[:, cols].sum()
        assert row.fill_rate == pytest.approx(expected)
        assert row.floor == 0.9
        assert row.gap == pytest.approx(row.fill_rate - 0.9)
        assert row.meets_floor == (row.fill_rate >= 0.9)
        logger.info(
            "floor proxy: store %s fill rate %.4f vs floor %.3f (gap %+.4f)",
            row.store_id,
            row.fill_rate,
            row.floor,
            row.gap,
        )
    assert [r.gap for r in report] == sorted(r.gap for r in report)
    assert {r.store_id for r in report} == set(env.store_ids)


def test_floor_proxy_report_orders_worst_first() -> None:
    rows = floor_proxy_report({"A": 0.95, "B": 0.85, "C": 0.9}, 0.9)
    assert [r.store_id for r in rows] == ["B", "C", "A"]
    assert [r.meets_floor for r in rows] == [False, True, True]


def test_get_set_attr_env_method_and_wrappers(panel: PairPanel) -> None:
    env = make(panel)
    env.reset()
    assert env.get_attr("episodes") == [1] * env.num_envs
    assert env.get_attr("render_mode", indices=[0, 7]) == [None, None]
    assert env.has_attr("cap_lifted")
    assert not env.has_attr("no_such_attribute")
    env.set_attr("shocks", False, indices=[0])
    assert env.get_attr("shocks", indices=[0, env.n_pairs]) == [False, True]
    results = env.env_method("lift_cap", ["FOODS_1"], indices=[0, 1])
    assert results == [None, None]
    assert env.worlds[0].cap_lifted == {"FOODS_1"}
    assert env.worlds[1].cap_lifted == set()
    assert env.worlds[0].smoother is not None
    assert env.worlds[0].smoother.cap_lifted == {"FOODS_1"}
    env.env_method("restore_cap", indices=0)
    assert env.worlds[0].cap_lifted == set()
    assert env.worlds[0].smoother.cap_lifted == set()
    metrics = env.env_method("metrics", indices=[0, 1, env.n_pairs])
    assert metrics[0] is metrics[1]
    assert metrics[0] is not metrics[2]
    assert env.env_is_wrapped(Monitor) == [False] * env.num_envs
    assert env.env_is_wrapped(Monitor, indices=[1, 2]) == [False, False]
    env.close()


def test_cap_lift_survives_a_new_episode(panel: PairPanel) -> None:
    env = make(panel)
    env.reset()
    env.env_method("lift_cap", ["HOBBIES_1"])
    run(env, DAYS)
    assert all(
        w.smoother is not None and w.smoother.cap_lifted == {"HOBBIES_1"} for w in env.worlds
    )
    env.env_method("restore_cap", ["HOBBIES_1"])
    assert all(w.cap_lifted == set() for w in env.worlds)


def test_works_with_vec_normalize_and_vec_monitor(panel: PairPanel) -> None:
    env = VecNormalize(VecMonitor(make(panel)), clip_obs=10.0)
    obs = env.reset()
    assert obs.shape == (env.num_envs, make(panel).feature_spec.size)
    for _ in range(DAYS):
        obs, rewards, dones, infos = env.step(np.full(env.num_envs, 6))
    assert dones.all()
    assert np.all(np.abs(infos[0]["terminal_observation"]) <= 10.0)
    assert "episode" in infos[0]
    assert np.isfinite(rewards).all()


def test_invalid_use_raises(panel: PairPanel) -> None:
    env = make(panel)
    env.reset()
    with pytest.raises(RuntimeError, match="step_async"):
        env.step_wait()
    with pytest.raises(ValueError, match="integer actions"):
        env.step_async(np.full(env.num_envs, 2.0))
    with pytest.raises(ValueError, match="integer actions"):
        env.step_async(np.full(3, 2))
    env.step_async(np.full(env.num_envs, 99))
    with pytest.raises(EngineError, match="actions"):
        env.step_wait()
    with pytest.raises(ValueError, match="n_worlds"):
        SharedPolicyVecEnv(panel, env.config, 0)
    with pytest.raises(RuntimeError, match="reset"):
        _ = make(panel).worlds[0].engine
    assert make(panel).worlds[0].episode_info() == {}


def test_panel_must_be_a_full_grid() -> None:
    ragged = panel_from_paths(synthetic_paths(n_pairs=4), FIRST_DATE, TRAIN_END)
    with pytest.raises(ValueError, match="every item at every store"):
        grid_order(ragged)
