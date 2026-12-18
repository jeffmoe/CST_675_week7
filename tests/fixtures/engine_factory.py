"""Hand-built engine inputs for simulator tests."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from rl_inventory.config import Config, load_config
from rl_inventory.env.engine import EngineInputs, EngineSettings, InventoryEngine
from rl_inventory.env.observation import FeatureSpec, build_feature_spec
from rl_inventory.env.scenario import EpisodeParams

BASE_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "base.yaml"
STORES = ("CA_1", "CA_2", "TX_1")


def config(*overrides: str) -> Config:
    """The base config with dotted overrides."""
    return load_config(overrides=list(overrides), base_path=BASE_CONFIG)


def params(**changes: float) -> EpisodeParams:
    """Base-case episode settings with no late orders, overridable per field."""
    base = EpisodeParams(
        base_lead_days=2,
        late_rate=0.0,
        late_delay_min_days=1,
        late_delay_max_days=2,
        warehouse_fill_rate=1.0,
        demand_noise=1.0,
        holding_rate=0.25,
        gross_margin=0.24,
        beta=0.5,
    )
    return dataclasses.replace(base, **changes)  # type: ignore[arg-type]


def inputs(
    forecast_mean: np.ndarray,
    *,
    fixed_demand: np.ndarray | None = None,
    mu: np.ndarray | float | None = None,
    price: np.ndarray | float = 10.0,
    history: float = 0.0,
    history_days: int = 28,
    dispersion: float = 0.2,
) -> EngineInputs:
    """Engine inputs for N pairs over T days from a (N, T) forecast mean."""
    mean = np.atleast_2d(np.asarray(forecast_mean, dtype=np.float64))
    n, t = mean.shape
    mu_arr = mean.mean(axis=1) if mu is None else np.broadcast_to(np.asarray(mu, float), (n,))
    stores = np.asarray([STORES[i % len(STORES)] for i in range(n)])
    return EngineInputs(
        dates=np.datetime64("2012-03-05") + np.arange(t).astype("timedelta64[D]"),
        forecast_mean=mean,
        dispersion=np.full((n, t), dispersion),
        demand_multiplier=np.ones(t),
        snap=np.zeros((n, t)),
        price_change=np.zeros((n, t)),
        events=np.zeros((t, 4), dtype=bool),
        history=np.full((n, history_days), history),
        mu=np.asarray(mu_arr, dtype=np.float64).copy(),
        unit_price=np.broadcast_to(np.asarray(price, float), (n,)).copy(),
        store_id=stores,
        cat_id=np.asarray(["FOODS"] * n),
        dept_id=np.asarray(["FOODS_1"] * n),
        supplier_id=np.asarray(["FOODS_1"] * n),
        item_id=np.asarray([f"FOODS_1_{i // len(STORES):03d}" for i in range(n)]),
        fixed_demand=None if fixed_demand is None else np.atleast_2d(fixed_demand).astype(np.int64),
    )


def engine(
    engine_inputs: EngineInputs,
    *,
    episode: EpisodeParams | None = None,
    seed: int = 0,
    cfg: Config | None = None,
    fixed_order_cost: float = 1.0,
    **kwargs: object,
) -> InventoryEngine:
    """An engine over ``engine_inputs`` with the base config's settings."""
    c = cfg or config()
    settings = dataclasses.replace(EngineSettings.from_config(c), fixed_order_cost=fixed_order_cost)
    spec: FeatureSpec = build_feature_spec(c)
    return InventoryEngine(
        engine_inputs,
        episode or params(),
        settings,
        spec,
        np.random.default_rng(seed),
        **kwargs,  # type: ignore[arg-type]
    )
