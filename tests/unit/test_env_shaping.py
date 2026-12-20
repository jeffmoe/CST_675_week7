"""Tests for the optional reward shaping (rl_inventory.env.shaping, ADR-044)."""

from __future__ import annotations

import numpy as np
import pytest

from fixtures import engine_factory as ef
from fixtures.panel_factory import (
    FIRST_DATE,
    TRAIN_END,
    grid_paths,
    split_overrides,
    synthetic_paths,
)
from rl_inventory.config import RewardConfig
from rl_inventory.env.coupled_env import SharedPolicyVecEnv
from rl_inventory.env.panel import PairPanel, panel_from_paths
from rl_inventory.env.shaping import shaping_cost, units_above_cover, units_below_floor
from rl_inventory.env.single_env import SingleStoreItemEnv

DAYS = 12


def _reward(floor: float = 0.0, cover: float = 0.0, days: float = 14.0) -> RewardConfig:
    return RewardConfig(
        floor_breach_penalty=floor, excess_cover_penalty=cover, excess_cover_days=days
    )


def test_units_below_floor() -> None:
    short = units_below_floor([10, 10, 0, 4], [9, 5, 0, 4], 0.9)
    assert short == pytest.approx([0.0, 4.0, 0.0, 0.0])


def test_units_above_cover() -> None:
    excess = units_above_cover([30, 10, 0], [1.0, 2.0, 0.5], 14.0)
    assert excess == pytest.approx([16.0, 0.0, 0.0])


def test_shaping_is_zero_when_off() -> None:
    extra = shaping_cost(
        _reward(),
        floor=0.9,
        demand=[10, 3],
        sales=[0, 0],
        on_hand=[500, 500],
        mu=[1.0, 1.0],
        unit_price=[2.0, 3.0],
    )
    assert extra == pytest.approx([0.0, 0.0])


def test_shaping_prices_each_term_per_unit() -> None:
    args = {
        "floor": 0.9,
        "demand": [10, 10],
        "sales": [5, 10],
        "on_hand": [0, 20],
        "mu": [1.0, 1.0],
        "unit_price": [2.0, 4.0],
    }
    floor_only = shaping_cost(_reward(floor=1.5), **args)  # type: ignore[arg-type]
    assert floor_only == pytest.approx([1.5 * 2.0 * 4.0, 0.0])
    cover_only = shaping_cost(_reward(cover=0.01, days=14.0), **args)  # type: ignore[arg-type]
    assert cover_only == pytest.approx([0.0, 0.01 * 4.0 * 6.0])
    both = shaping_cost(_reward(floor=1.5, cover=0.01), **args)  # type: ignore[arg-type]
    assert both == pytest.approx(floor_only + cover_only)


def test_reward_config_rejects_negative_or_zero_values() -> None:
    with pytest.raises(ValueError, match="floor_breach_penalty"):
        _reward(floor=-1.0)
    with pytest.raises(ValueError, match="excess_cover_penalty"):
        _reward(cover=-0.1)
    with pytest.raises(ValueError, match="excess_cover_days"):
        _reward(days=0.0)


@pytest.fixture(scope="module")
def panel() -> PairPanel:
    return panel_from_paths(grid_paths(2, 2), FIRST_DATE, TRAIN_END)


def _vec(panel: PairPanel, *extra: str) -> SharedPolicyVecEnv:
    cfg = ef.config(*split_overrides(), f"env.episode_length={DAYS}", *extra)
    return SharedPolicyVecEnv(panel, cfg, 1, seed=5)


def _roll(env: SharedPolicyVecEnv, k: int) -> tuple[np.ndarray, np.ndarray]:
    env.reset()
    rewards = []
    for _ in range(DAYS - 1):
        env.step_async(np.full(env.num_envs, k, dtype=np.int64))
        rewards.append(env.step_wait()[1])
    trace = env.worlds[0].engine.trace
    raw = trace.holding_cost + trace.lost_sales_cost + trace.ordering_cost
    return np.asarray(rewards), raw[: DAYS - 1]


@pytest.mark.parametrize(
    ("setting", "k"),
    [("reward.excess_cover_penalty=0.05", 21), ("reward.floor_breach_penalty=2.0", 0)],
)
def test_vec_env_shaping_changes_the_reward_but_not_the_raw_cost(
    panel: PairPanel, setting: str, k: int
) -> None:
    plain_rewards, plain_cost = _roll(_vec(panel), k)
    shaped_env = _vec(panel, setting, "reward.excess_cover_days=2.0")
    shaped_rewards, shaped_cost = _roll(shaped_env, k)
    assert np.array_equal(plain_cost, shaped_cost)
    assert (shaped_rewards <= plain_rewards + 1e-6).all()
    assert (shaped_rewards < plain_rewards - 1e-6).any()
    world = shaped_env.worlds[0]
    metrics = world.metrics()
    assert metrics["total_cost"] == pytest.approx(float(plain_cost.sum()))


def test_vec_env_reward_matches_the_shaping_formula(panel: PairPanel) -> None:
    env = _vec(panel, "reward.excess_cover_penalty=0.05", "reward.excess_cover_days=2.0")
    env.reset()
    env.step_async(np.full(env.num_envs, 21, dtype=np.int64))
    rewards = env.step_wait()[1]
    engine = env.worlds[0].engine
    tr = engine.trace
    raw = tr.holding_cost[0] + tr.lost_sales_cost[0] + tr.ordering_cost[0]
    extra = (
        0.05 * engine.inputs.unit_price * units_above_cover(tr.on_hand[0], engine.inputs.mu, 2.0)
    )
    expected = -(raw + extra) / (engine.inputs.mu * engine.inputs.unit_price)
    assert rewards == pytest.approx(expected.astype(np.float32), rel=1e-5)


def test_single_env_shaping_keeps_raw_cost_in_info() -> None:
    one = panel_from_paths(synthetic_paths(n_pairs=2), FIRST_DATE, TRAIN_END)
    base = (*split_overrides(), "env.episode_length=30")
    plain = SingleStoreItemEnv(one, ef.config(*base), pair=0)
    shaped = SingleStoreItemEnv(
        one,
        ef.config(*base, "reward.excess_cover_penalty=0.05", "reward.excess_cover_days=1.0"),
        pair=0,
    )
    plain.reset(seed=1)
    shaped.reset(seed=1)
    scale = float(one.mu[0] * one.unit_price[0])
    lower = 0
    for _ in range(8):
        _, r_plain, *_, info_plain = plain.step(np.int64(21))
        _, r_shaped, *_, info_shaped = shaped.step(np.int64(21))
        assert info_shaped["total_cost"] == pytest.approx(info_plain["total_cost"])
        assert r_plain == pytest.approx(-info_plain["total_cost"] / scale)
        assert float(r_shaped) <= float(r_plain) + 1e-9
        lower += float(r_shaped) < float(r_plain)
    assert lower > 0


def test_no_reward_section_means_no_shaping() -> None:
    extra = shaping_cost(
        None, floor=0.9, demand=[10], sales=[0], on_hand=[99], mu=[1.0], unit_price=[2.0]
    )
    assert extra == pytest.approx([0.0])
