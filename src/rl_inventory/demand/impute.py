"""De-censoring: replace likely stockout days with estimated demand (plan Section 4.1).

A flagged day of store ``s``, item ``i`` and date ``t`` gets demand estimated from the
same item at comparable stores on the same date:

``demand = level(s, i) * sum_j sales(j, i, t) / sum_j level(j, i)``

``level`` is a store-item's mean daily sales over the training window, on days that
were not flagged. Comparable stores ``j`` sell the same item, were not flagged on day
``t`` and have a positive level. Stores in the same state are preferred; when there
are none, every state is used. When no store is comparable (a single-store item, or an
item out of stock everywhere that day), the run's ``lambda_used`` is the estimate.

The original ``sales`` column is never changed: ``demand_decensored`` sits next to it.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from rl_inventory.config import CensoringConfig, SplitConfig
from rl_inventory.data.split import window_mask
from rl_inventory.demand.censoring import detect_stockouts, with_threshold

logger = logging.getLogger(__name__)

SOURCE_OBSERVED = "observed"
SOURCE_SAME_STATE = "same_state"
SOURCE_ANY_STATE = "any_state"
SOURCE_LAMBDA = "lambda"
SOURCES = (SOURCE_OBSERVED, SOURCE_SAME_STATE, SOURCE_ANY_STATE, SOURCE_LAMBDA)
SOURCE_DTYPE = pd.CategoricalDtype(list(SOURCES))

REPORT_GROUPS = ("store_id", "cat_id", "snap")
"""Breakdowns of the de-censoring report."""


class ImputeError(ValueError):
    """Raised when a frame lacks the columns de-censoring needs."""


def training_level(frame: pd.DataFrame, split: SplitConfig) -> pd.Series:
    """Per-row mean daily sales of the row's store-item over unflagged training days.

    NaN for a store-item with no unflagged training day.
    """
    usable = window_mask(frame["date"], split.train_start, split.train_end) & ~frame[
        "stockout_flag"
    ].to_numpy(dtype=bool)
    masked = frame["sales"].astype(np.float64).where(usable)
    level: pd.Series = masked.groupby(
        [frame["store_id"], frame["item_id"]], observed=True, sort=False
    ).transform("mean")
    named: pd.Series = level.rename("level")
    return named


def _group_sum(values: pd.Series, keys: list[pd.Series]) -> pd.Series:
    summed: pd.Series = values.groupby(keys, observed=True, sort=False).transform("sum")
    return summed


def impute_demand(frame: pd.DataFrame, split: SplitConfig) -> pd.DataFrame:
    """Add ``demand_decensored``, ``impute_source`` and ``level`` to a flagged frame.

    Args:
        frame: Output of :func:`rl_inventory.demand.censoring.detect_stockouts`, with
            ``state_id`` as well.
        split: Supplies the training window used for each store-item's level.

    Returns:
        A copy of ``frame`` with ``demand_decensored`` (float32; equal to ``sales`` on
        unflagged days), ``impute_source`` (one of :data:`SOURCES`) and ``level``.

    Raises:
        ImputeError: If a needed column is missing.
    """
    needed = ["store_id", "item_id", "state_id", "date", "sales", "stockout_flag", "lambda_used"]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        msg = f"de-censoring needs columns {missing}; run detect_stockouts first"
        raise ImputeError(msg)
    out: pd.DataFrame = frame.copy()
    flag = out["stockout_flag"].to_numpy(dtype=bool)
    level = training_level(out, split)
    eligible = ~flag & (level.fillna(0.0) > 0).to_numpy()
    sales = out["sales"].astype(np.float64)
    elig_sales = sales.where(eligible, 0.0)
    elig_level = level.where(eligible, 0.0)
    elig_n = pd.Series(eligible.astype(np.int64), index=out.index)

    item_day = [out["item_id"], out["date"]]
    item_day_state = [*item_day, out["state_id"]]
    n_state = _group_sum(elig_n, item_day_state).to_numpy()
    n_all = _group_sum(elig_n, item_day).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio_state = (
            _group_sum(elig_sales, item_day_state) / _group_sum(elig_level, item_day_state)
        ).to_numpy()
        ratio_all = (_group_sum(elig_sales, item_day) / _group_sum(elig_level, item_day)).to_numpy()

    own_level = level.to_numpy(dtype=np.float64)
    has_level = ~np.isnan(own_level)
    use_state = flag & has_level & (n_state > 0)
    use_all = flag & has_level & ~use_state & (n_all > 0)
    use_lambda = flag & ~use_state & ~use_all

    demand = sales.to_numpy(dtype=np.float64).copy()
    demand[use_state] = own_level[use_state] * ratio_state[use_state]
    demand[use_all] = own_level[use_all] * ratio_all[use_all]
    fallback = out["lambda_used"].to_numpy(dtype=np.float64)[use_lambda]
    demand[use_lambda] = np.nan_to_num(fallback, nan=0.0)

    source = np.full(len(out), SOURCE_OBSERVED, dtype=object)
    source[use_state] = SOURCE_SAME_STATE
    source[use_all] = SOURCE_ANY_STATE
    source[use_lambda] = SOURCE_LAMBDA
    out["demand_decensored"] = demand.astype(np.float32)
    out["impute_source"] = pd.Categorical(source, dtype=SOURCE_DTYPE)
    out["level"] = level.astype(np.float32)
    logger.info(
        "de-censored %d flagged days: %d from same-state stores, %d from other states, "
        "%d from lambda; %.1f units added",
        int(flag.sum()),
        int(use_state.sum()),
        int(use_all.sum()),
        int(use_lambda.sum()),
        float(demand.sum() - sales.sum()),
    )
    return out


def decensor(frame: pd.DataFrame, censoring: CensoringConfig, split: SplitConfig) -> pd.DataFrame:
    """Detect stockouts and impute demand on a long table (both steps of 4.1, step 1)."""
    return impute_demand(detect_stockouts(frame, censoring), split)


def _breakdown(frame: pd.DataFrame, by: str) -> list[dict[str, Any]]:
    added = frame["demand_decensored"].astype(np.float64) - frame["sales"].astype(np.float64)
    grouped = (
        frame.assign(_added=added, _flag=frame["stockout_flag"].astype(np.int64))
        .groupby(by, observed=True)
        .agg(
            days=("_flag", "size"),
            flagged_days=("_flag", "sum"),
            sales=("sales", "sum"),
            units_added=("_added", "sum"),
        )
        .reset_index()
    )
    rows: list[dict[str, Any]] = []
    for rec in grouped.to_dict("records"):
        days = int(rec["days"])
        sales = float(rec["sales"])
        rows.append(
            {
                by: rec[by] if isinstance(rec[by], str) else int(rec[by]),
                "days": days,
                "flagged_days": int(rec["flagged_days"]),
                "share_flagged": int(rec["flagged_days"]) / days if days else 0.0,
                "units_added": round(float(rec["units_added"]), 3),
                "units_added_share_of_sales": float(rec["units_added"]) / sales if sales else 0.0,
            }
        )
    return rows


def totals(frame: pd.DataFrame) -> dict[str, Any]:
    """Chain-level counts of flagged days, runs and units added."""
    flag = frame["stockout_flag"].to_numpy(dtype=bool)
    sales = float(frame["sales"].astype(np.float64).sum())
    added = float(frame["demand_decensored"].astype(np.float64).sum()) - sales
    flagged_runs = frame.loc[flag, "run_id"].nunique()
    intermittent = frame["intermittent"].to_numpy(dtype=bool)
    return {
        "days": len(frame),
        "flagged_days": int(flag.sum()),
        "share_flagged": float(flag.mean()) if len(frame) else 0.0,
        "flagged_runs": int(flagged_runs),
        "intermittent_days": int(intermittent.sum()),
        "intermittent_series": int(
            frame.loc[intermittent, ["store_id", "item_id"]].drop_duplicates().shape[0]
        ),
        "units_added": round(added, 3),
        "units_added_share_of_sales": added / sales if sales else 0.0,
        "impute_sources": {
            str(k): int(v) for k, v in frame["impute_source"].value_counts().sort_index().items()
        },
    }


def decensor_report(frame: pd.DataFrame, p_threshold: float) -> dict[str, Any]:
    """Share of days flagged and units added, overall and by store, category and SNAP."""
    report: dict[str, Any] = {"p_threshold": p_threshold, "totals": totals(frame)}
    for by in REPORT_GROUPS:
        if by in frame.columns:
            report[f"by_{by}"] = _breakdown(frame, by)
    return report


def sensitivity(
    frame: pd.DataFrame,
    censoring: CensoringConfig,
    split: SplitConfig,
    thresholds: Iterable[float],
) -> list[dict[str, Any]]:
    """Re-run de-censoring at each threshold and summarise the result.

    Returns:
        One entry per threshold with the chain totals and the SNAP breakdown.
    """
    rows: list[dict[str, Any]] = []
    for p in thresholds:
        result = decensor(frame, with_threshold(censoring, p), split)
        entry: dict[str, Any] = {"p_threshold": p, **totals(result)}
        if "snap" in result.columns:
            entry["by_snap"] = _breakdown(result, "snap")
        rows.append(entry)
    return rows
