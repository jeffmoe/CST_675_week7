"""Slow checks of the shared-policy VecEnv: SB3 PPO trains on it, and a full year is fast."""

from __future__ import annotations

import logging
import time

import numpy as np
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from fixtures import engine_factory as ef
from fixtures.panel_factory import FIRST_DATE, TRAIN_END, grid_paths, split_overrides
from rl_inventory.env.coupled_env import SharedPolicyVecEnv
from rl_inventory.env.panel import panel_from_paths

logger = logging.getLogger(__name__)

ROLLOUT_SECONDS_MAX = 60.0


@pytest.mark.slow
def test_ppo_runs_two_updates_on_a_tiny_world() -> None:
    panel = panel_from_paths(grid_paths(n_items=2, n_stores=2), FIRST_DATE, TRAIN_END)
    cfg = ef.config(*split_overrides(), "env.episode_length=20")
    env = VecNormalize(SharedPolicyVecEnv(panel, cfg, n_worlds=2, seed=5))
    n_steps = 16
    model = PPO(
        "MlpPolicy",
        env,
        n_steps=n_steps,
        batch_size=32,
        n_epochs=1,
        seed=5,
        device="cpu",
        policy_kwargs={"net_arch": [32, 32]},
    )
    model.learn(total_timesteps=2 * n_steps * env.num_envs)
    assert model.num_timesteps == 2 * n_steps * env.num_envs
    assert model._n_updates == 2
    actions, _ = model.predict(env.reset(), deterministic=True)
    assert actions.shape == (env.num_envs,)
    assert np.all((actions >= 0) & (actions <= cfg.env.max_days_of_cover))


@pytest.mark.slow
def test_a_year_of_three_worlds_of_30_items_at_10_stores_runs_in_under_a_minute() -> None:
    panel = panel_from_paths(grid_paths(n_items=30, n_stores=10), FIRST_DATE, TRAIN_END)
    cfg = ef.config(*split_overrides())
    env = SharedPolicyVecEnv(panel, cfg, n_worlds=3, seed=1)
    assert env.num_envs == 900
    rng = np.random.default_rng(0)
    began = time.perf_counter()
    env.reset()
    for _ in range(cfg.env.episode_length):
        env.step_async(rng.integers(0, cfg.env.n_actions, env.num_envs))
        _, _, dones, infos = env.step_wait()
    elapsed = time.perf_counter() - began
    logger.info("365-day rollout of 900 slots took %.2f s", elapsed)
    assert dones.all()
    assert all("world_metrics" in infos[w * env.n_pairs] for w in range(3))
    assert elapsed < ROLLOUT_SECONDS_MAX
