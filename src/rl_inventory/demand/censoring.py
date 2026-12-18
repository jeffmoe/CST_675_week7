"""Stockout detection on runs of zero sales (plan Sections 1.4 and 4.1, step 1).

M5 has no stockout flag. A run of ``r`` consecutive zero-sales days is flagged as a
likely stockout when it would be very unlikely under the item's recent sales rate:
``P(r zeros | Poisson(lambda)) = exp(-lambda * r) < p_threshold``.

``lambda`` is the store-item's mean daily sales over the ``lookback_days`` before the
run, so the run itself is never part of its own rate. A run with fewer than
``min_history_days`` days before it (for example at the very start of a series) uses
the ``lookback_days`` after the run instead. When neither side has enough days, every
available day on both sides is used, and a run that covers the whole series gets
``lambda = 0``. A run whose ``lambda`` is below ``min_rate`` belongs to an intermittent
seller and is never flagged.

Everything here is vectorised over the whole long table: rows are sorted by
``(store_id, item_id, date)`` and runs are found with cumulative sums, so the cost is
linear in the number of rows.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from rl_inventory.config import CensoringConfig
from rl_inventory.data import schema

logger = logging.getLogger(__name__)

NO_RUN = -1
"""``run_id`` of a day with positive sales."""

CENSORING_COLUMNS = ("stockout_flag", "run_id", "run_length", "lambda_used", "intermittent")
"""Columns added by :func:`detect_stockouts`."""


class CensoringError(ValueError):
    """Raised when the input to stockout detection is malformed."""


@dataclass(frozen=True)
class Runs:
    """Zero-sales runs of a sorted long table, one entry per run.

    Attributes:
        start: Row index of the run's first day.
        length: Number of days in the run.
        lam: Sales rate used to judge the run.
        source: Where ``lam`` came from: 0 = days before, 1 = days after, 2 = both
            sides (too little history on either), 3 = none (the run is the series).
    """

    start: npt.NDArray[np.int64]
    length: npt.NDArray[np.int64]
    lam: npt.NDArray[np.float64]
    source: npt.NDArray[np.int8]


def sort_series(frame: pd.DataFrame) -> pd.DataFrame:
    """Sort rows by store, item and date and reset the index.

    Raises:
        CensoringError: If a required column is missing or sales are negative or null.
    """
    required = [*schema.SERIES_KEYS, "date", "sales"]
    missing = [c for c in required if c not in frame.columns]
    if missing:
        msg = f"stockout detection needs columns {missing}"
        raise CensoringError(msg)
    sales = frame["sales"]
    if sales.isna().any() or (sales < 0).any():
        msg = "sales must be non-negative and non-null before stockout detection"
        raise CensoringError(msg)
    ordered: pd.DataFrame = frame.sort_values([*schema.SERIES_KEYS, "date"], ignore_index=True)
    return ordered


def series_bounds(frame: pd.DataFrame) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Per-row first and one-past-last row index of the row's series.

    ``frame`` must be sorted by :func:`sort_series`.
    """
    codes = frame.groupby(list(schema.SERIES_KEYS), observed=True, sort=False).ngroup()
    code = codes.to_numpy(dtype=np.int64)
    n = len(code)
    new_series = np.ones(n, dtype=bool)
    new_series[1:] = code[1:] != code[:-1]
    starts = np.flatnonzero(new_series)
    ends = np.append(starts[1:], n)
    series_index = np.cumsum(new_series) - 1
    return starts[series_index], ends[series_index]


def find_runs(
    sales: npt.NDArray[np.float64],
    first: npt.NDArray[np.int64],
    end: npt.NDArray[np.int64],
    lookback_days: int,
    min_history_days: int,
) -> Runs:
    """Locate maximal zero-sales runs and the sales rate that judges each one.

    Args:
        sales: Daily sales of the sorted long table.
        first: Per-row index of the series' first row (from :func:`series_bounds`).
        end: Per-row index one past the series' last row.
        lookback_days: Days before the run used for ``lambda``.
        min_history_days: Fewer days than this before the run: use the days after it.

    Returns:
        The runs, in row order.
    """
    n = len(sales)
    zero = sales == 0
    prev_zero = np.zeros(n, dtype=bool)
    prev_zero[1:] = zero[:-1]
    new_series = np.ones(n, dtype=bool)
    new_series[1:] = first[1:] != first[:-1]
    is_start = zero & (~prev_zero | new_series)
    starts = np.flatnonzero(is_start)
    run_of_row = np.cumsum(is_start) - 1
    zero_rows = np.flatnonzero(zero)
    length = np.bincount(run_of_row[zero_rows], minlength=len(starts)).astype(np.int64)

    csum = np.concatenate([[0.0], np.cumsum(sales, dtype=np.float64)])
    run_first = first[starts]
    run_end = end[starts]
    before_lo = np.maximum(run_first, starts - lookback_days)
    n_before = starts - before_lo
    after_lo = starts + length
    after_hi = np.minimum(run_end, after_lo + lookback_days)
    n_after = after_hi - after_lo
    sum_before = csum[starts] - csum[before_lo]
    sum_after = csum[after_hi] - csum[after_lo]
    n_both = n_before + n_after
    with np.errstate(invalid="ignore", divide="ignore"):
        lam_before = sum_before / n_before
        lam_after = sum_after / n_after
        lam_both = np.where(n_both > 0, (sum_before + sum_after) / n_both, 0.0)
    use_before = n_before >= min_history_days
    use_after = ~use_before & (n_after >= min_history_days)
    source = np.select([use_before, use_after, n_both > 0], [0, 1, 2], 3).astype(np.int8)
    lam = np.select([use_before, use_after], [lam_before, lam_after], lam_both)
    return Runs(
        start=starts.astype(np.int64), length=length, lam=lam.astype(np.float64), source=source
    )


def flag_runs(runs: Runs, p_threshold: float, min_rate: float) -> npt.NDArray[np.bool_]:
    """Flag runs with ``lambda >= min_rate`` and ``exp(-lambda * r) < p_threshold``."""
    p_zero_run = np.exp(-runs.lam * runs.length)
    flagged: npt.NDArray[np.bool_] = (runs.lam >= min_rate) & (p_zero_run < p_threshold)
    return flagged


def detect_stockouts(frame: pd.DataFrame, censoring: CensoringConfig) -> pd.DataFrame:
    """Flag likely stockout days on a long table.

    Args:
        frame: Long table with ``store_id``, ``item_id``, ``date`` and ``sales``; dates
            must be contiguous within each series (``rl-inventory data validate``).
        censoring: Threshold, lookback and minimum-rate settings.

    Returns:
        ``frame`` sorted by store, item and date, with the columns of
        :data:`CENSORING_COLUMNS` added: ``stockout_flag`` (bool), ``run_id`` (int32,
        :data:`NO_RUN` on days with sales), ``run_length`` (int32, 0 on days with
        sales), ``lambda_used`` (float32, NaN on days with sales) and ``intermittent``
        (bool: zero day of a run with ``lambda`` below ``min_rate``).
    """
    out = sort_series(frame)
    sales = out["sales"].to_numpy(dtype=np.float64)
    first, end = series_bounds(out)
    runs = find_runs(sales, first, end, censoring.lookback_days, censoring.min_history_days)
    flagged = flag_runs(runs, censoring.p_threshold, censoring.min_rate)

    n = len(out)
    run_id = np.full(n, NO_RUN, dtype=np.int32)
    zero_rows = np.flatnonzero(sales == 0)
    row_run = np.repeat(np.arange(len(runs.start), dtype=np.int32), runs.length)
    run_id[zero_rows] = row_run
    in_run = run_id != NO_RUN
    lookup = np.where(in_run, run_id, 0)

    length = np.zeros(n, dtype=np.int32)
    lam = np.full(n, np.nan, dtype=np.float32)
    flag = np.zeros(n, dtype=bool)
    intermittent = np.zeros(n, dtype=bool)
    if len(runs.start):
        length = np.where(in_run, runs.length[lookup], 0).astype(np.int32)
        lam = np.where(in_run, runs.lam[lookup], np.nan).astype(np.float32)
        flag = in_run & flagged[lookup]
        intermittent = in_run & (runs.lam[lookup] < censoring.min_rate)

    out["stockout_flag"] = flag
    out["run_id"] = run_id
    out["run_length"] = length
    out["lambda_used"] = lam
    out["intermittent"] = intermittent
    logger.info(
        "stockouts: %d of %d zero runs flagged (%d days, %.2f%% of rows) at p < %g; "
        "%d runs intermittent (lambda < %g); %d runs judged on later days",
        int(flagged.sum()),
        len(runs.start),
        int(flag.sum()),
        100.0 * flag.mean() if n else 0.0,
        censoring.p_threshold,
        int(np.sum(runs.lam < censoring.min_rate)),
        censoring.min_rate,
        int(np.sum(runs.source > 0)),
    )
    return out


def with_threshold(censoring: CensoringConfig, p_threshold: float) -> CensoringConfig:
    """Copy of ``censoring`` with a different ``p_threshold`` (for sensitivity runs)."""
    return censoring.model_copy(update={"p_threshold": p_threshold})
