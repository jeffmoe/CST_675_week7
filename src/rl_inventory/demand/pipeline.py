"""File-level steps behind ``rl-inventory decensor``, ``demand fit`` and ``demand gate-a``.

The modelling code in :mod:`~rl_inventory.demand.censoring`,
:mod:`~rl_inventory.demand.impute`, :mod:`~rl_inventory.demand.forecast` and
:mod:`~rl_inventory.demand.gate_a` works on DataFrames; this module reads and writes
the files around it.

Inputs and outputs, with ``processed`` = ``data.processed_dir`` and ``results`` =
``demand.results_dir``:

* ``decensor``: the long table for the items of the active sample mode
  (``rl-inventory data sample``) -> ``processed/decensored.parquet`` and
  ``results/decensor_report.json``.
* ``demand fit``: ``decensored.parquet`` -> ``processed/demand_paths.parquet``,
  ``results/forecast_metrics.json`` and ``results/lightgbm_model.txt``.
* ``demand gate-a``: ``demand_paths.parquet`` -> ``results/gate_a.json``.
"""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rl_inventory.config import Config
from rl_inventory.data import schema
from rl_inventory.data.sample import load_sample, sample_dir
from rl_inventory.demand.forecast import fit_demand, forecast_metrics
from rl_inventory.demand.gate_a import GateAResult, evaluate_gate_a, holdout_rows
from rl_inventory.demand.impute import decensor, decensor_report, sensitivity

logger = logging.getLogger(__name__)

DECENSORED_FILE = "decensored.parquet"
DEMAND_PATHS_FILE = "demand_paths.parquet"
DECENSOR_REPORT_FILE = "decensor_report.json"
FORECAST_METRICS_FILE = "forecast_metrics.json"
MODEL_FILE = "lightgbm_model.txt"
GATE_A_FILE = "gate_a.json"
SENSITIVITY_COLUMNS = ("store_id", "item_id", "state_id", "cat_id", "date", "snap", "sales")
"""Columns the threshold sensitivity runs need (keeps their memory small)."""


class DemandPipelineError(RuntimeError):
    """Raised when an input file of a demand step is missing."""


def _jsonable(value: Any) -> Any:
    """Replace NaN and infinity with None and numpy scalars with Python ones."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write ``payload`` as indented JSON (NaN becomes null), creating parent folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2) + "\n", encoding="utf-8")
    return path


def _require(path: Path, step: str) -> Path:
    if not path.is_file():
        msg = f"{path} not found; run `rl-inventory {step}` first"
        raise DemandPipelineError(msg)
    return path


def load_sample_with_segments(config: Config) -> pd.DataFrame:
    """Long table of the active sample, with each item's velocity ``segment``."""
    data = config.data
    frame = load_sample(data)
    items_path = sample_dir(data.processed_dir, data.sample.mode) / schema.SAMPLE_ITEMS_FILE
    segments = pd.read_parquet(items_path, columns=["item_id", "segment"])
    lookup = dict(
        zip(segments["item_id"].astype(str), segments["segment"].astype(str), strict=True)
    )
    frame["segment"] = frame["item_id"].astype(str).map(lookup).astype("category")
    return frame


def run_decensor(config: Config) -> pd.DataFrame:
    """Flag stockouts, impute demand, and write the table and the report."""
    censoring = config.demand.censoring
    split = config.data.split
    frame = load_sample_with_segments(config)
    result = decensor(frame, censoring, split)
    out = config.data.processed_dir / DECENSORED_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(out, index=False)
    report = {
        "sample_mode": config.data.sample.mode,
        "series": int(result.groupby(list(schema.SERIES_KEYS), observed=True).ngroups),
        "lookback_days": censoring.lookback_days,
        "min_rate": censoring.min_rate,
        **decensor_report(result, censoring.p_threshold),
        "sensitivity": sensitivity(
            frame[[c for c in SENSITIVITY_COLUMNS if c in frame.columns]],
            censoring,
            split,
            censoring.sensitivity_thresholds,
        ),
    }
    path = write_json(config.demand.results_dir / DECENSOR_REPORT_FILE, report)
    logger.info("wrote %s (%d rows) and %s", out, len(result), path)
    return result


def run_fit(config: Config) -> dict[str, Any]:
    """Fit the demand model, export the demand paths and score the holdout year."""
    forecast = config.demand.forecast
    split = config.data.split
    source = _require(config.data.processed_dir / DECENSORED_FILE, "decensor")
    frame = pd.read_parquet(source)
    fitted = fit_demand(frame, forecast, split, config.seed)
    out = config.data.processed_dir / DEMAND_PATHS_FILE
    fitted.paths.to_parquet(out, index=False)
    results = config.demand.results_dir
    results.mkdir(parents=True, exist_ok=True)
    fitted.booster.save_model(str(results / MODEL_FILE))
    metrics = {
        "sample_mode": config.data.sample.mode,
        "features": list(fitted.features),
        **forecast_metrics(fitted.paths, forecast, split),
    }
    path = write_json(results / FORECAST_METRICS_FILE, metrics)
    logger.info("wrote %s (%d rows) and %s", out, len(fitted.paths), path)
    return metrics


def run_gate_a(config: Config) -> GateAResult:
    """Run Gate A on the exported demand paths and write ``gate_a.json``."""
    split = config.data.split
    source = _require(config.data.processed_dir / DEMAND_PATHS_FILE, "demand fit")
    paths = pd.read_parquet(source)
    holdout = holdout_rows(paths, split)
    rng = np.random.default_rng(config.seed)
    result = evaluate_gate_a(holdout, config.demand.gate_a, pd.Timestamp(split.holdout_start), rng)
    payload = {"sample_mode": config.data.sample.mode, "seed": config.seed, **result.to_dict()}
    path = write_json(config.demand.results_dir / GATE_A_FILE, payload)
    logger.info("wrote %s", path)
    return result
