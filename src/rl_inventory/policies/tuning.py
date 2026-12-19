"""Per store-item tuning of the baselines on the training window (plan Sections 3.4, 4.1).

Parameters are searched in days of cover (``S = z * mu``, ``s = s_days * mu``,
``r = c * mu``), so one grid from ``baselines.tuning`` fits every item.

Every candidate is simulated with **common random numbers**: the same demand paths and
the same lead-time delays, drawn once per simulated year, for every candidate and pair.
Differences in cost therefore come from the policy alone.

Candidates are evaluated in *candidate worlds*: the panel is copied once per candidate,
and each copy gets its own item and supplier ids, so the allocation and smoothing rules
act within a copy (every pair using that candidate) but never across copies. Each pair
then keeps the candidate with the lowest total raw cost over the simulated years
(docs/design/decisions.md, ADR-026). Copies are simulated together in one vectorised
engine, split into joblib tasks of at most ``chunk_slots`` slots.

Results are cached in ``results/baselines/params.parquet`` under a hash of the config and
the panel, so a rerun with the same inputs reads them back.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from joblib import Parallel, delayed

from rl_inventory.config import Config, TuningConfig
from rl_inventory.demand.forecast import sample_demand
from rl_inventory.env.engine import EngineInputs, EngineSettings
from rl_inventory.env.panel import PairPanel
from rl_inventory.env.scenario import Scenario, base_params, history_days, valid_starts
from rl_inventory.policies.base import IntArray, Policy
from rl_inventory.policies.baselines import BaseStock, CappedBaseStock, SsPolicy
from rl_inventory.policies.simulate import build_run, run_policy

logger = logging.getLogger(__name__)

PARAMS_FILE = "params.parquet"
TUNABLE = ("base_stock", "ss", "capped_base_stock")
DAY_COLUMNS: dict[str, tuple[str, ...]] = {
    "base_stock": ("target_days",),
    "ss": ("reorder_days", "target_days"),
    "capped_base_stock": ("target_days", "cap_days"),
}
UNIT_COLUMNS = {"target_days": "target", "reorder_days": "reorder_point", "cap_days": "cap"}
DAYS_PER_WEEK = 7


class TuningError(ValueError):
    """Raised when tuning cannot run (no training years, unknown policy, uncalibrated K)."""


# --- grids and policies -----------------------------------------------------------------


def candidate_grid(name: str, tuning: TuningConfig) -> pd.DataFrame:
    """Candidate parameters of policy ``name`` in days of cover, one row per candidate.

    Raises:
        TuningError: If ``name`` is not a tunable policy.
    """
    if name == "base_stock":
        bs: pd.DataFrame = pd.DataFrame({"target_days": tuning.base_stock.target_days.values()})
        return bs
    if name == "ss":
        g = tuning.ss
        rows = [
            (s, big) for s in g.reorder_days.values() for big in g.target_days.values() if s < big
        ]
        ss: pd.DataFrame = pd.DataFrame(rows, columns=["reorder_days", "target_days"])
        return ss
    if name == "capped_base_stock":
        g2 = tuning.capped_base_stock
        rows = [(z, c) for z in g2.target_days.values() for c in g2.cap_days.values()]
        capped: pd.DataFrame = pd.DataFrame(rows, columns=["target_days", "cap_days"])
        return capped
    msg = f"unknown tunable policy {name!r}; expected one of {TUNABLE}"
    raise TuningError(msg)


def policy_from_days(name: str, days: pd.DataFrame, mu: npt.ArrayLike) -> Policy:
    """Policy ``name`` with per-slot parameters ``days`` (one row per slot) times ``mu``."""
    m = np.asarray(mu, dtype=np.float64)
    if name == "base_stock":
        return BaseStock.from_days(days["target_days"].to_numpy(), m)
    if name == "ss":
        return SsPolicy.from_days(
            days["reorder_days"].to_numpy(), days["target_days"].to_numpy(), m
        )
    if name == "capped_base_stock":
        return CappedBaseStock.from_days(
            days["target_days"].to_numpy(), days["cap_days"].to_numpy(), m
        )
    msg = f"unknown tunable policy {name!r}; expected one of {TUNABLE}"
    raise TuningError(msg)


# --- common random numbers --------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CommonRandomNumbers:
    """Demand and lead-time delays shared by every candidate.

    Attributes:
        starts: Panel column where each simulated year starts.
        horizon_days: Days per simulated year.
        demand: Demand per year, each of shape (N, horizon_days).
        delay: Extra lead-time days of an order shipped on each pair-day, same shapes.
    """

    starts: tuple[int, ...]
    horizon_days: int
    demand: tuple[IntArray, ...]
    delay: tuple[IntArray, ...]

    @property
    def n_years(self) -> int:
        """Number of simulated years."""
        return len(self.starts)


def draw_common_numbers(
    panel: PairPanel,
    config: Config,
    *,
    n_years: int,
    horizon_days: int,
    seed: int,
) -> CommonRandomNumbers:
    """Draw ``n_years`` base-case years inside the training window.

    Starts are drawn without replacement when enough exist. Demand follows the panel's
    negative binomial forecast (no shocks); delays follow the base late rate.

    Raises:
        TuningError: If no year fits the training window.
    """
    split = config.data.split
    starts = valid_starts(
        panel, (split.train_start, split.train_end), horizon_days, history_days(config)
    )
    if len(starts) == 0:
        msg = f"no {horizon_days}-day year with a forecast for every pair fits the training window"
        raise TuningError(msg)
    rng = np.random.default_rng(np.random.SeedSequence(seed))
    chosen = rng.choice(starts, size=n_years, replace=len(starts) < n_years)
    params = base_params(config)
    n = panel.n_pairs
    demand, delay = [], []
    for start in chosen:
        window = slice(int(start), int(start) + horizon_days)
        mean = panel.forecast_mean[:, window]
        alpha = panel.dispersion[:, window] * params.demand_noise
        demand.append(sample_demand(mean, alpha, rng))
        late = rng.random((n, horizon_days)) < params.late_rate
        extra = rng.integers(
            params.late_delay_min_days, params.late_delay_max_days + 1, (n, horizon_days)
        )
        delay.append(np.where(late, extra, 0).astype(np.int64))
    return CommonRandomNumbers(
        starts=tuple(int(s) for s in chosen),
        horizon_days=horizon_days,
        demand=tuple(demand),
        delay=tuple(delay),
    )


# --- candidate worlds -------------------------------------------------------------------


def _tile(values: npt.NDArray[Any], copies: int) -> npt.NDArray[Any]:
    reps = (copies,) + (1,) * (values.ndim - 1)
    tiled: npt.NDArray[Any] = np.tile(values, reps)
    return tiled


def _tag(ids: npt.NDArray[np.str_], copies: int) -> npt.NDArray[np.str_]:
    tagged: npt.NDArray[np.str_] = np.asarray(
        [f"{v}#{c}" for c in range(copies) for v in ids.tolist()], dtype=str
    )
    return tagged


def candidate_inputs(inputs: EngineInputs, copies: int) -> EngineInputs:
    """``copies`` copies of ``inputs``; copy ``c`` holds slots ``c * N .. (c + 1) * N - 1``.

    Item and supplier ids are tagged with the copy, so the fixed rules never couple two
    copies.
    """
    t = _tile
    fixed_demand = None if inputs.fixed_demand is None else t(inputs.fixed_demand, copies)
    fixed_delay = None if inputs.fixed_delay is None else t(inputs.fixed_delay, copies)
    return dataclasses.replace(
        inputs,
        forecast_mean=t(inputs.forecast_mean, copies),
        dispersion=t(inputs.dispersion, copies),
        snap=t(inputs.snap, copies),
        price_change=t(inputs.price_change, copies),
        history=t(inputs.history, copies),
        mu=t(inputs.mu, copies),
        unit_price=t(inputs.unit_price, copies),
        store_id=t(inputs.store_id, copies),
        cat_id=t(inputs.cat_id, copies),
        dept_id=t(inputs.dept_id, copies),
        supplier_id=_tag(inputs.supplier_id, copies),
        item_id=_tag(inputs.item_id, copies),
        fixed_demand=fixed_demand,
        fixed_delay=fixed_delay,
    )


def evaluate_candidates(
    panel: PairPanel,
    config: Config,
    name: str,
    grid: pd.DataFrame,
    crn: CommonRandomNumbers,
) -> pd.DataFrame:
    """Simulate every candidate of ``grid`` at every pair over the common years.

    Returns:
        One row per (candidate, pair): ``candidate`` (the grid index), ``pair``,
        ``cost``, ``demand``, ``sales``, ``orders`` and ``days`` summed over the years.
    """
    copies, n = len(grid), panel.n_pairs
    days = grid.loc[grid.index.repeat(n)].reset_index(drop=True)
    params = base_params(config)
    # Record noise would draw from the engine's random stream and break common numbers.
    settings = dataclasses.replace(EngineSettings.from_config(config), noise_enabled=False)
    totals = {k: np.zeros(copies * n) for k in ("cost", "demand", "sales", "orders")}
    for year in range(crn.n_years):
        scenario = Scenario(
            start=crn.starts[year], length=crn.horizon_days, params=params, shock=None
        )
        base = EngineInputs.from_panel(panel, scenario, history_days(config))
        base = dataclasses.replace(base, fixed_demand=crn.demand[year], fixed_delay=crn.delay[year])
        inputs = candidate_inputs(base, copies)
        run = build_run(inputs, params, config, np.random.default_rng(0), settings=settings)
        run_policy(policy_from_days(name, days, inputs.mu), run.engine)
        tr = run.engine.trace
        totals["cost"] += tr.total_cost.sum(axis=0)
        totals["demand"] += tr.demand.sum(axis=0)
        totals["sales"] += tr.sales.sum(axis=0)
        totals["orders"] += ((tr.orders > 0) | (tr.shipped > 0)).sum(axis=0)
    result: pd.DataFrame = pd.DataFrame(
        {
            "candidate": np.repeat(grid.index.to_numpy(), n),
            "pair": np.tile(np.arange(n), copies),
            **totals,
            "days": crn.n_years * crn.horizon_days,
        }
    )
    return result


def _chunks(grid: pd.DataFrame, n_pairs: int, chunk_slots: int) -> list[pd.DataFrame]:
    per_task = max(chunk_slots // max(n_pairs, 1), 1)
    return [grid.iloc[i : i + per_task] for i in range(0, len(grid), per_task)]


def select_best(
    name: str, grid: pd.DataFrame, results: pd.DataFrame, panel: PairPanel
) -> pd.DataFrame:
    """Lowest-cost candidate per pair (ties go to the earlier grid row), with its metrics."""
    ordered = results.sort_values(["pair", "cost", "candidate"], kind="stable")
    best = ordered.drop_duplicates("pair").sort_values("pair").reset_index(drop=True)
    params = grid.loc[best["candidate"]].reset_index(drop=True)
    pairs = best["pair"].to_numpy()
    mu = panel.mu[pairs]
    out: pd.DataFrame = pd.DataFrame(
        {
            "policy": name,
            "store_id": panel.store_id[pairs],
            "item_id": panel.item_id[pairs],
            "mu": mu,
        }
    )
    for col in ("target_days", "reorder_days", "cap_days"):
        out[col] = params[col].to_numpy() if col in params else np.nan
        out[UNIT_COLUMNS[col]] = out[col] * mu
    demand = best["demand"].to_numpy(dtype=np.float64)
    out["cost"] = best["cost"].to_numpy()
    out["fill_rate"] = np.where(demand > 0, best["sales"] / np.where(demand > 0, demand, 1), 1.0)
    out["orders_per_week"] = best["orders"] / (best["days"] / DAYS_PER_WEEK)
    return out


def tune_policy(
    panel: PairPanel,
    config: Config,
    name: str,
    crn: CommonRandomNumbers,
    *,
    n_jobs: int | None = None,
) -> pd.DataFrame:
    """Tune one policy for every pair of ``panel``; one row per pair (see :func:`select_best`)."""
    tuning = config.baselines.tuning
    grid = candidate_grid(name, tuning)
    chunks = _chunks(grid, panel.n_pairs, tuning.chunk_slots)
    jobs = tuning.n_jobs if n_jobs is None else n_jobs
    logger.info(
        "tuning %s: %d candidates x %d pairs x %d years in %d task(s)",
        name,
        len(grid),
        panel.n_pairs,
        crn.n_years,
        len(chunks),
    )
    if jobs == 1 or len(chunks) == 1:
        parts = [evaluate_candidates(panel, config, name, chunk, crn) for chunk in chunks]
    else:
        parallel = Parallel(n_jobs=jobs)
        parts = parallel(
            delayed(evaluate_candidates)(panel, config, name, chunk, crn) for chunk in chunks
        )
    return select_best(name, grid, pd.concat(parts, ignore_index=True), panel)


# --- config, cache and entry point ------------------------------------------------------


def panel_fingerprint(panel: PairPanel) -> str:
    """Hash of the panel's ids, dates and forecasts."""
    h = hashlib.sha256()
    for ids in (panel.store_id, panel.item_id, panel.supplier_id):
        h.update("|".join(ids.tolist()).encode())
    h.update(np.asarray(panel.dates).astype("datetime64[D]").astype(np.int64).tobytes())
    for values in (panel.forecast_mean, panel.dispersion, panel.mu, panel.unit_price):
        h.update(np.nan_to_num(np.asarray(values, dtype=np.float64), nan=-1.0).tobytes())
    return h.hexdigest()


def config_hash(config: Config, panel: PairPanel) -> str:
    """Short hash of the config and panel: the cache key of tuned parameters.

    The ``training`` and ``evaluation`` sections do not change the tuning, so they are
    left out: a different PPO setting or replication count reuses the cache. Nor do the
    joblib worker count and chunk size, which only decide how the same candidates are
    split across processes.
    """
    exclude: dict[str, Any] = {
        "training": True,
        "evaluation": True,
        "baselines": {"tuning": {"n_jobs": True, "chunk_slots": True}},
    }
    payload = json.dumps(config.model_dump(mode="json", exclude=exclude), sort_keys=True)
    h = hashlib.sha256(payload.encode())
    h.update(panel_fingerprint(panel).encode())
    return h.hexdigest()[:16]


def resolve_fixed_order_cost(config: Config) -> Config:
    """``config`` with ``K`` from ``baselines.calibrated_path`` when the config has none.

    Raises:
        TuningError: If ``K`` is not set and no calibrated file exists.
    """
    if config.costs.fixed_order_cost is not None:
        return config
    path = config.baselines.calibrated_path
    if not path.is_file():
        msg = (
            "costs.fixed_order_cost is not calibrated: run `rl-inventory baselines "
            f"calibrate-k` first (writes {path}) or set it with --set"
        )
        raise TuningError(msg)
    # Imported here: calibrate_k imports this module.
    from rl_inventory.policies.calibrate_k import read_calibrated_k  # noqa: PLC0415

    k = read_calibrated_k(path)
    logger.info("using K = %.4f from %s", k, path)
    costs = config.costs.model_copy(update={"fixed_order_cost": k})
    return config.model_copy(update={"costs": costs})


def tune(
    panel: PairPanel,
    config: Config,
    *,
    names: Sequence[str] = TUNABLE,
    results_dir: Path | None = None,
    n_jobs: int | None = None,
    force: bool = False,
) -> pd.DataFrame:
    """Tune ``names`` for every pair, reading and writing the params cache.

    Returns:
        One row per (policy, pair) with the parameters in days and units, the total cost
        over the simulated years, the winner's fill rate and orders per week, and
        ``config_hash``.
    """
    unknown = sorted(set(names) - set(TUNABLE))
    if unknown:
        msg = f"unknown tunable policies {unknown}; expected some of {TUNABLE}"
        raise TuningError(msg)
    key = config_hash(config, panel)
    path = (results_dir or config.baselines.results_dir) / PARAMS_FILE
    cached = read_params(path)
    mine = cached[cached["config_hash"] == key] if not cached.empty else cached
    have = set(mine["policy"]) if not mine.empty else set()
    todo = [n for n in names if force or n not in have]
    if not todo:
        logger.info("tuned parameters for %s read from %s (config %s)", list(names), path, key)
        hit: pd.DataFrame = mine[mine["policy"].isin(names)].reset_index(drop=True)
        return hit
    t = config.baselines.tuning
    crn = draw_common_numbers(
        panel, config, n_years=t.n_years, horizon_days=t.horizon_days, seed=config.seed
    )
    fresh = []
    for name in todo:
        table = tune_policy(panel, config, name, crn, n_jobs=n_jobs)
        table["n_years"] = crn.n_years
        table["horizon_days"] = crn.horizon_days
        table["fixed_order_cost"] = config.costs.fixed_order_cost
        table["config_hash"] = key
        fresh.append(table)
        logger.info(
            "%s tuned: median cost %.2f, median fill rate %.4f, median %.2f orders/week",
            name,
            table["cost"].median(),
            table["fill_rate"].median(),
            table["orders_per_week"].median(),
        )
    new = pd.concat(fresh, ignore_index=True)
    keep = cached
    if not cached.empty:
        drop = (cached["config_hash"] == key) & cached["policy"].isin(todo)
        keep = cached[~drop]
    combined = pd.concat([df for df in (keep, new) if not df.empty], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(path, index=False)
    logger.info("wrote %d tuned rows to %s (config %s)", len(new), path, key)
    out = combined[(combined["config_hash"] == key) & combined["policy"].isin(names)]
    tuned: pd.DataFrame = out.reset_index(drop=True)
    return tuned


def read_params(path: Path) -> pd.DataFrame:
    """The params cache, or an empty table if it does not exist."""
    if not path.is_file():
        empty: pd.DataFrame = pd.DataFrame()
        return empty
    table: pd.DataFrame = pd.read_parquet(path)
    return table


def cached_params(panel: PairPanel, config: Config, name: str) -> pd.DataFrame:
    """Cached tuned rows of ``name`` for this config and panel.

    Raises:
        TuningError: If ``baselines tune`` has not been run for them.
    """
    key = config_hash(config, panel)
    path = config.baselines.results_dir / PARAMS_FILE
    table = read_params(path)
    if not table.empty:
        table = table[(table["config_hash"] == key) & (table["policy"] == name)]
    if table.empty:
        msg = f"no tuned {name} parameters for config {key} in {path}; run `baselines tune`"
        raise TuningError(msg)
    rows: pd.DataFrame = table.reset_index(drop=True)
    return rows


def tuned_days(table: pd.DataFrame, name: str, panel: PairPanel) -> pd.DataFrame:
    """Day parameters of ``name`` in the panel's pair order.

    Raises:
        TuningError: If a pair has no tuned row.
    """
    rows = table[table["policy"] == name].set_index(["store_id", "item_id"])
    keys = pd.MultiIndex.from_arrays([panel.store_id, panel.item_id])
    missing = keys.difference(rows.index)
    if len(missing):
        msg = f"{len(missing)} pair(s) have no tuned {name} parameters; run baselines tune"
        raise TuningError(msg)
    picked: pd.DataFrame = rows.loc[keys, list(DAY_COLUMNS[name])].reset_index(drop=True)
    return picked
