"""Tests for the gymnasium environment (rl_inventory.env.single_env)."""

from __future__ import annotations

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from fixtures import engine_factory as ef
from fixtures.panel_factory import FIRST_DATE, TRAIN_END, split_overrides, synthetic_paths
from rl_inventory.env.panel import PairPanel, panel_from_paths
from rl_inventory.env.single_env import SingleStoreItemEnv

INFO_KEYS = {
    "holding_cost",
    "lost_sales_cost",
    "ordering_cost",
    "total_cost",
    "demand",
    "sales",
    "lost",
    "order",
    "shipped",
    "cum_demand",
    "cum_sales",
    "fill_rate",
}


@pytest.fixture
def panel() -> PairPanel:
    return panel_from_paths(synthetic_paths(n_pairs=4), FIRST_DATE, TRAIN_END)


def make(panel: PairPanel, *extra: str, **kwargs: object) -> SingleStoreItemEnv:
    cfg = ef.config(*split_overrides(), "env.episode_length=30", *extra)
    return SingleStoreItemEnv(panel, cfg, **kwargs)  # type: ignore[arg-type]


def test_check_env_passes(panel: PairPanel) -> None:
    check_env(make(panel), skip_render_check=True)


def test_spaces(panel: PairPanel) -> None:
    env = make(panel)
    assert env.action_space.n == 22
    assert env.observation_space.shape == (env.feature_spec.size,)
    obs, info = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    assert {"pair", "store_id", "item_id", "start_date", "shock"} <= set(info)


def test_reward_is_scaled_cost_and_info_has_components(panel: PairPanel) -> None:
    env = make(panel, "costs.fixed_order_cost=1.5", pair=1)
    env.reset(seed=3)
    scale = float(panel.mu[1] * panel.unit_price[1])
    for _ in range(10):
        _, reward, terminated, truncated, info = env.step(np.int64(8))
        assert set(info) == INFO_KEYS
        total = info["holding_cost"] + info["lost_sales_cost"] + info["ordering_cost"]
        assert info["total_cost"] == pytest.approx(total)
        assert reward == pytest.approx(-total / scale)
        assert not terminated
        assert not truncated
        assert info["sales"] + info["lost"] == info["demand"]


def test_episode_truncates_at_its_length(panel: PairPanel) -> None:
    env = make(panel)
    env.reset(seed=1)
    flags = [env.step(5)[3] for _ in range(30)]
    assert flags == [False] * 29 + [True]
    with pytest.raises(Exception, match="over"):
        env.step(5)


def test_same_seed_same_episode(panel: PairPanel) -> None:
    def rollout(seed: int) -> list[float]:
        env = make(panel)
        env.reset(seed=seed)
        return [float(env.step(k % 22)[1]) for k in range(30)]

    assert rollout(4) == rollout(4)
    assert rollout(4) != rollout(5)


def test_fixed_pair_and_replay(panel: PairPanel) -> None:
    env = make(panel, pair=2, demand_source="replay", start=200, randomize=False, shocks=False)
    _, info = env.reset(seed=0)
    assert info["pair"] == 2
    assert info["start_date"] == str(panel.dates[200])
    demands = [env.step(10)[4]["demand"] for _ in range(5)]
    assert demands == np.rint(panel.demand[2, 200:205]).astype(int).tolist()


def test_errors(panel: PairPanel) -> None:
    env = make(panel)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(1)
    with pytest.raises(ValueError, match="pair"):
        make(panel, pair=9)
    with pytest.raises(ValueError, match="no pairs"):
        make(panel.select(np.zeros(panel.n_pairs, dtype=bool)))
