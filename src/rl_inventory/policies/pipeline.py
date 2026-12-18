"""File-level steps behind ``rl-inventory baselines calibrate-k | tune | simulate``.

All three read ``processed/demand_paths.parquet`` (``rl-inventory demand fit``):

* ``calibrate-k`` writes ``baselines.calibrated_path`` (``configs/calibrated.yaml``) and
  ``results/baselines/calibration.json``.
* ``tune`` writes ``results/baselines/params.parquet``.
* ``simulate`` writes ``results/baselines/simulate_<policy>_<period>.json``.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from rl_inventory.config import Config
from rl_inventory.demand.pipeline import DEMAND_PATHS_FILE
from rl_inventory.env.panel import PairPanel, panel_from_paths
from rl_inventory.policies.base import Policy
from rl_inventory.policies.baselines import FallbackPolicy, ForecastNewsvendor
from rl_inventory.policies.calibrate_k import calibrate_k, write_calibrated
from rl_inventory.policies.simulate import Period, simulate_period
from rl_inventory.policies.tuning import (
    TUNABLE,
    TuningError,
    cached_params,
    policy_from_days,
    resolve_fixed_order_cost,
    tune,
    tuned_days,
)

logger = logging.getLogger(__name__)

POLICIES = (*TUNABLE, "newsvendor", "fallback")
"""Names accepted by ``baselines simulate --policy``."""
CALIBRATION_FILE = "calibration.json"


def load_panel(config: Config) -> PairPanel:
    """Panel of every pair in the demand paths.

    Raises:
        TuningError: If the demand paths are missing.
    """
    path = config.data.processed_dir / DEMAND_PATHS_FILE
    if not path.is_file():
        msg = f"{path} not found; run `rl-inventory demand fit` first"
        raise TuningError(msg)
    split = config.data.split
    return panel_from_paths(pd.read_parquet(path), split.train_start, split.train_end)


def run_calibrate_k(config: Config) -> dict[str, Any]:
    """Calibrate K and write it; returns the calibration summary."""
    panel = load_panel(config)
    result = calibrate_k(panel, config)
    write_calibrated(config.baselines.calibrated_path, result, config)
    summary = dataclasses.asdict(result)
    out = config.baselines.results_dir / CALIBRATION_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    return summary


def run_tune(config: Config) -> pd.DataFrame:
    """Tune every tunable baseline for every pair (cached)."""
    resolved = resolve_fixed_order_cost(config)
    return tune(load_panel(resolved), resolved)


def build_policy(name: str, config: Config, panel: PairPanel) -> Policy:
    """Policy ``name`` for the pairs of ``panel``, from the tuned parameters if needed.

    Raises:
        TuningError: If ``name`` is unknown or its parameters are not tuned.
    """
    if name == "newsvendor":
        return ForecastNewsvendor(config.baselines.newsvendor_max_ratio)
    if name not in POLICIES:
        msg = f"unknown policy {name!r}; expected one of {POLICIES}"
        raise TuningError(msg)
    tuned_name = "base_stock" if name == "fallback" else name
    table = cached_params(panel, config, tuned_name)
    if name == "fallback":
        return FallbackPolicy.from_table(table, panel.store_id, panel.item_id)
    return policy_from_days(name, tuned_days(table, name, panel), panel.mu)


def run_simulate(config: Config, policy: str, period: Period) -> dict[str, Any]:
    """Simulate one baseline over the train or holdout period and write its metrics."""
    resolved = resolve_fixed_order_cost(config)
    panel = load_panel(resolved)
    metrics = simulate_period(build_policy(policy, resolved, panel), panel, resolved, period)
    metrics["policy"] = policy
    out: Path = resolved.baselines.results_dir / f"simulate_{policy}_{period}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8", newline="\n")
    logger.info("wrote %s", out)
    return metrics
