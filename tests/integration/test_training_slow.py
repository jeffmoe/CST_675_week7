"""Slow training tests: the smoke config's run time and a learning-sanity check."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecNormalize

from fixtures.engine_factory import BASE_CONFIG
from fixtures.panel_factory import grid_paths, split_overrides
from rl_inventory.config import Config, load_config
from rl_inventory.env.coupled_env import SharedPolicyVecEnv
from rl_inventory.training import train as tr

pytestmark = pytest.mark.slow
logger = logging.getLogger(__name__)

REPO = BASE_CONFIG.parents[1]
SMOKE = REPO / "configs" / "smoke.yaml"
M5_DAYS = 1941  # 2011-01-29 .. 2016-05-22, so the smoke config's split applies unchanged
SMOKE_BUDGET_SECONDS = 120.0

# Learning sanity: PPO must close at least this share of the cost gap between a uniformly
# random k and the tuned base-stock. A cost ratio is no use here: with deterministic demand
# the optimum (k = 3) holds almost nothing, so k = 4 already costs about 5x as much.
# Measured locally: 0.78 (PPO 20.3, random 88.0, base-stock 1.4); see docs/training.md.
GAP_CLOSED_MIN = 0.70
DETERMINISTIC_DEMAND = (1.0, 3.0, 6.0)  # units/day of each item (constant every day)


def run_paths(tmp_path: Path, data_dir: Path) -> tr.RunPaths:
    return tr.RunPaths(
        data_dir=data_dir,
        model_dir=tmp_path / "model",
        output_dir=tmp_path / "output",
        checkpoint_dir=tmp_path / "checkpoints",
    )


def test_smoke_config_trains_within_budget(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    paths = grid_paths(n_items=9, n_stores=10, n_days=M5_DAYS)
    paths.to_parquet(data / "demand_paths.parquet", index=False)
    config = load_config(
        SMOKE,
        ["costs.fixed_order_cost=0.2", f"training.run_dir={tmp_path}"],
        base_path=BASE_CONFIG,
    )
    began = time.perf_counter()
    result = tr.train(config, run_paths(tmp_path, data))
    seconds = time.perf_counter() - began
    logger.info("smoke training: %d timesteps in %.1f s", result.num_timesteps, seconds)
    assert result.num_timesteps == config.require_training().total_timesteps
    assert seconds < SMOKE_BUDGET_SECONDS
    for name in ("model.zip", "vecnormalize.pkl", "feature_spec.json", "config.yaml"):
        assert (tmp_path / "model" / name).is_file()
    assert (tmp_path / "output" / "reward_history.csv").is_file()


def deterministic_paths() -> pd.DataFrame:
    """Every pair sells the same whole number of units every day; forecast = demand."""
    frame = grid_paths(n_items=len(DETERMINISTIC_DEMAND), n_stores=2)
    item_ids = sorted(frame["item_id"].unique())
    level = frame["item_id"].map(dict(zip(item_ids, DETERMINISTIC_DEMAND, strict=True)))
    value = level.to_numpy(dtype=np.float32)
    return frame.assign(
        demand_decensored=value,
        forecast_mean=value,
        mu=value,
        dispersion=np.float32(0.01),
        event_type_1=None,
        snap=np.int8(0),
    )


def sanity_config(tmp_path: Path) -> Config:
    return load_config(
        SMOKE,
        [
            *split_overrides(),
            f"training.run_dir={tmp_path}",
            "seed=3",
            "costs.fixed_order_cost=0.0",
            "env.lead_time.base_days=2",
            "env.lead_time.late_rate=0.0",
            "env.warehouse.fill_rate=1.0",
            "env.smoothing.enabled=false",
            "env.randomization.enabled=false",
            "env.shocks.probability=0.0",
            "training.demand_source=replay",
            "training.world.items_per_world=null",
            # Deviations from the smoke settings, each needed to learn in about a minute:
            "env.episode_length=100",  # the plan's horizon; 28 days leave few decisions
            "training.evaluation.validation_days=100",
            "training.ppo.ent_coef=0.001",  # 0.01 keeps sampling high k, which sticks
            "training.ppo.n_epochs=10",  # the ppo.yaml value
            "training.ppo.batch_size=768",  # one rollout: 2 worlds x 6 pairs x 64 steps
            "training.total_timesteps=230400",
            "training.evaluation.eval_freq_timesteps=76800",
        ],
        base_path=BASE_CONFIG,
    )


def episode_cost(env: SharedPolicyVecEnv, choose: object) -> float:
    """Raw cost of one evaluation episode; ``choose(obs) -> k`` per slot."""
    obs = np.asarray(env.reset())
    while True:
        env.step_async(np.asarray(choose(obs), dtype=np.int64))  # type: ignore[operator]
        raw, _, dones, infos = env.step_wait()
        obs = np.asarray(raw)
        if dones.any():
            return float(infos[0]["world_metrics"]["total_cost"])


def test_ppo_learns_deterministic_demand(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    deterministic_paths().to_parquet(data / "demand_paths.parquet", index=False)
    config = sanity_config(tmp_path)
    tr.train(config, run_paths(tmp_path, data))

    resolved = tr.resolve_config(config, run_paths(tmp_path, data))
    cut, start, days = tr.validation_split(resolved)
    env = tr.make_eval_env(tr.load_panel(cut, config.data.split.train_end), cut, start, days)
    n, max_k = env.num_envs, config.env.max_days_of_cover

    model = PPO.load(tmp_path / "model" / "model.zip", device="cpu")
    norm = VecNormalize.load(str(tmp_path / "model" / "vecnormalize.pkl"), env)
    norm.training = False
    ppo = episode_cost(
        env, lambda obs: model.predict(norm.normalize_obs(obs), deterministic=True)[0]
    )
    rng = np.random.default_rng(0)
    random = float(
        np.mean([episode_cost(env, lambda _: rng.integers(0, max_k + 1, n)) for _ in range(5)])
    )
    # Constant demand: forecast = mu, so a constant k is base-stock with S = k * mu.
    sweep = {k: episode_cost(env, lambda _, k=k: np.full(n, k)) for k in range(max_k + 1)}
    best_k = min(sweep, key=sweep.__getitem__)
    base_stock = sweep[best_k]
    gap_closed = (random - ppo) / (random - base_stock)
    logger.warning(
        "learning sanity: PPO %.1f, random %.1f, tuned base-stock %.1f (k=%d); "
        "gap closed %.3f, PPO / base-stock %.3f",
        ppo,
        random,
        base_stock,
        best_k,
        gap_closed,
        ppo / base_stock,
    )
    assert ppo < random
    assert gap_closed >= GAP_CLOSED_MIN
