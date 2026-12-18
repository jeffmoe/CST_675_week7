"""Synthetic long tables with known true demand and planted stockouts.

Each store-item has a true daily demand drawn from a Poisson (or, with ``dispersion``,
a negative binomial) around ``rate * store_factor * weekday_factor * snap_factor``.
Stockouts are planted as runs of days on which sales are forced to zero while the true
demand is kept, so detection and imputation can be scored against the truth.

Runs are planted one per block of the series, after a burn-in of ``burn_in`` days, so
every run has a clean trailing window. The truth travels with the rows as the columns
``true_demand`` and ``planted``, so it stays aligned when a step re-sorts the frame.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

FIRST_DATE = dt.date(2020, 1, 1)
STORES = (("CA_1", "CA"), ("CA_2", "CA"), ("TX_1", "TX"), ("TX_2", "TX"))
WEEKDAY_FACTOR = np.array([0.9, 0.85, 0.85, 0.9, 1.05, 1.25, 1.2])
SNAP_UPLIFT = 1.2


def synthetic_demand(
    *,
    rates: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0, 6.0, 8.0),
    stores: tuple[tuple[str, str], ...] = STORES,
    n_days: int = 400,
    runs_per_series: int = 3,
    run_length: tuple[int, int] = (5, 12),
    burn_in: int = 35,
    dispersion: float = 0.0,
    seed: int = 0,
) -> pd.DataFrame:
    """Build a synthetic table: one item per rate, every item at every store.

    Items alternate between FOODS (SNAP-sensitive) and HOBBIES. Rows are sorted by
    store, item and date.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(FIRST_DATE, periods=n_days, freq="D")
    weekday = WEEKDAY_FACTOR[np.asarray(dates.day_of_week)]
    snap_by_state = {
        "CA": np.asarray(dates.day <= 10),
        "TX": np.asarray((dates.day >= 6) & (dates.day <= 15)),
    }
    parts: list[pd.DataFrame] = []
    block = (n_days - burn_in) // max(runs_per_series, 1)
    for i, rate in enumerate(rates):
        cat = "FOODS" if i % 2 == 0 else "HOBBIES"
        item = f"{cat}_1_{i + 1:03d}"
        for store, state in stores:
            snap = snap_by_state[state]
            factor = rng.uniform(0.7, 1.3)
            mean = rate * factor * weekday
            if cat == "FOODS":
                mean = mean * np.where(snap, SNAP_UPLIFT, 1.0)
            lam = rng.gamma(1 / dispersion, dispersion * mean) if dispersion > 0 else mean
            truth = rng.poisson(lam).astype(np.int64)
            planted = np.zeros(n_days, dtype=bool)
            for r in range(runs_per_series):
                lo = burn_in + r * block
                length = int(rng.integers(run_length[0], run_length[1] + 1))
                start = int(rng.integers(lo, max(lo + 1, lo + block - length)))
                planted[start : start + length] = True
            sales = np.where(planted, 0, truth)
            parts.append(
                pd.DataFrame(
                    {
                        "store_id": store,
                        "item_id": item,
                        "dept_id": f"{cat}_1",
                        "cat_id": cat,
                        "state_id": state,
                        "d": np.arange(1, n_days + 1, dtype=np.int16),
                        "date": dates,
                        "event_type_1": None,
                        "event_type_2": None,
                        "snap": snap.astype(np.int8),
                        "sell_price": np.float32(2.0 + i),
                        "price_change_vs_4wk": np.float32(0.0),
                        "sales": sales.astype(np.int16),
                        "segment": "fast" if rate >= 4 else "medium",
                        "true_demand": truth,
                        "planted": planted,
                    }
                )
            )
    frame = pd.concat(parts, ignore_index=True)
    frame = frame.sort_values(["store_id", "item_id", "date"], ignore_index=True)
    for col in ("store_id", "item_id", "dept_id", "cat_id", "state_id", "segment"):
        frame[col] = frame[col].astype("category")
    for col in ("event_type_1", "event_type_2"):
        frame[col] = frame[col].astype(pd.CategoricalDtype(["Cultural", "Sporting"]))
    return frame


def precision_recall(flagged: np.ndarray, planted: np.ndarray) -> tuple[float, float]:
    """Day-level precision and recall of stockout flags against the planted truth."""
    tp = float(np.sum(flagged & planted))
    precision = tp / max(float(flagged.sum()), 1.0)
    recall = tp / max(float(planted.sum()), 1.0)
    return precision, recall
