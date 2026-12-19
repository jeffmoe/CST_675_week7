"""A trained model directory for the serving tests, and request records built from engines."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np

from fixtures.panel_factory import grid_paths, split_overrides
from rl_inventory.config import Config, load_config
from rl_inventory.env.engine import InventoryEngine
from rl_inventory.training import train as tr

REPO = Path(__file__).resolve().parents[2]
BASE_CONFIG = REPO / "configs" / "base.yaml"
SMOKE = REPO / "configs" / "smoke.yaml"
LOCAL_SMOKE_MODEL = REPO / "results" / "training" / "smoke" / "model"
"""Where ``rl-inventory train --config configs/smoke.yaml`` leaves its model."""

TINY = (
    *split_overrides(),
    "env.episode_length=12",
    "costs.fixed_order_cost=0.2",
    "training.world.n_worlds=2",
    "training.world.items_per_world=2",
    "training.ppo.n_steps=16",
    "training.ppo.batch_size=64",
    "training.ppo.n_epochs=1",
    "training.ppo.net_arch_pi=[16]",
    "training.ppo.net_arch_vf=[16]",
    "training.evaluation.validation_days=14",
    "training.evaluation.eval_freq_timesteps=128",
    "training.checkpoint_freq_timesteps=128",
    "training.total_timesteps=256",
)


def tiny_config(root: Path) -> Config:
    """The smoke config shrunk to train in seconds on the synthetic grid."""
    return load_config(
        SMOKE,
        [*TINY, f"data.processed_dir={root / 'data'}", f"training.run_dir={root}"],
        base_path=BASE_CONFIG,
    )


def train_tiny_model(root: Path) -> Path:
    """Train a tiny PPO on synthetic paths; returns its model folder."""
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    grid_paths(n_items=3, n_stores=2).to_parquet(data / "demand_paths.parquet", index=False)
    config = tiny_config(root)
    tr.train(config, tr.RunPaths.resolve(config))
    return root / "model"


def engine_records(engine: InventoryEngine, **extra: Any) -> list[dict[str, Any]]:
    """Request records describing ``engine``'s pairs on its current day."""
    t = engine.day
    inputs = engine.inputs
    window = max(engine.spec.demand_windows)
    h = engine._history_len
    recent = engine._demand_buffer[:, h + t - window : h + t]
    date = dt.date.fromisoformat(str(inputs.dates[t])[:10])
    events = [e for e, on in zip(engine.spec.event_types, inputs.events[t], strict=True) if on]
    on_time = engine.on_time_rate()
    records = []
    for i in range(len(inputs.mu)):
        records.append(
            {
                "store_id": str(inputs.store_id[i]),
                "item_id": str(inputs.item_id[i]),
                "dept_id": str(inputs.dept_id[i]),
                "cat_id": str(inputs.cat_id[i]),
                "date": date.isoformat(),
                "on_hand": int(engine.recorded_on_hand[i]),
                "in_transit": [int(v) for v in engine.pipeline[i]],
                "recent_demand": [float(v) for v in recent[i]],
                "event_types": events,
                "snap": bool(inputs.snap[i, t]),
                "price_change_vs_4wk": float(inputs.price_change[i, t]),
                "mu": float(inputs.mu[i]),
                "mu_hat": float(inputs.forecast_mean[i, t]),
                "lead_time_mean": engine.params.lead_time_mean,
                "lead_time_std": engine.params.lead_time_std,
                "on_time_rate": float(on_time[i]),
                "warehouse_fill_ratio": engine.last_fill_ratio,
                **extra,
            }
        )
    return records


def random_actions(n: int, max_k: int, rng: np.random.Generator) -> np.ndarray:
    """Integer days-of-cover actions, to move an engine to a non-trivial state."""
    return rng.integers(0, max_k + 1, size=n)
