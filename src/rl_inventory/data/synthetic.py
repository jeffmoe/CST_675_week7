"""Synthetic demand paths in the ``demand_paths.parquet`` layout.

The test suite and the notebook's dry run (``DRY_RUN=1``) use these instead of M5: a
few items at a few stores with steady weekly-seasonal Poisson demand, on M5's dates.
They exercise the pipeline; they say nothing about how a policy does on real data.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from rl_inventory.data import schema

FIRST_DATE = dt.date(2011, 1, 29)
N_DAYS = 500
TRAIN_END = FIRST_DATE + dt.timedelta(days=429)
HOLDOUT_START = TRAIN_END + dt.timedelta(days=1)
HOLDOUT_END = FIRST_DATE + dt.timedelta(days=N_DAYS - 1)
DEPARTMENTS = ("FOODS_1", "HOBBIES_1", "HOUSEHOLD_2")
SATURDAY = 5
SNAP_LAST_DAY = 10
"""SNAP benefits fall on days 1 to 10 of each month here."""


def synthetic_paths(n_pairs: int = 6, n_days: int = N_DAYS, seed: int = 0) -> pd.DataFrame:
    """Demand paths of ``n_pairs`` store-item pairs with steady weekly-seasonal means."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(FIRST_DATE, periods=n_days, freq="D")
    weekday = np.asarray(dates.day_of_week)
    snap = np.asarray(dates.day <= SNAP_LAST_DAY).astype(np.int8)
    event = np.where(np.arange(n_days) % 30 == 0, "Sporting", None)
    parts = []
    for p in range(n_pairs):
        dept = DEPARTMENTS[p % len(DEPARTMENTS)]
        store = schema.M5_STORES[p % len(schema.M5_STORES)]
        rate = float(rng.uniform(0.5, 8.0))
        mean = rate * (1 + 0.2 * (weekday >= SATURDAY))
        price = float(rng.uniform(1.0, 10.0))
        parts.append(
            pd.DataFrame(
                {
                    "store_id": store,
                    "item_id": f"{dept}_{p + 1:03d}",
                    "dept_id": dept,
                    "cat_id": dept.rsplit("_", 1)[0],
                    "state_id": store[:2],
                    "supplier_id": dept,
                    "date": dates,
                    "event_type_1": event,
                    "event_type_2": None,
                    "snap": snap,
                    "sell_price": np.float32(price),
                    "price_change_vs_4wk": np.float32(0.0),
                    "demand_decensored": rng.poisson(mean).astype(np.float32),
                    "forecast_mean": mean.astype(np.float32),
                    "dispersion": np.float32(0.2),
                    "mu": np.float32(rate * 1.057),
                }
            )
        )
    paths: pd.DataFrame = pd.concat(parts, ignore_index=True)
    return paths


def split_overrides() -> list[str]:
    """Dotted overrides that put the config's split on the synthetic dates."""
    return [
        f"data.split.train_start={FIRST_DATE.isoformat()}",
        f"data.split.train_end={TRAIN_END.isoformat()}",
        f"data.split.holdout_start={HOLDOUT_START.isoformat()}",
        f"data.split.holdout_end={HOLDOUT_END.isoformat()}",
    ]


def grid_paths(
    n_items: int = 3, n_stores: int = 2, n_days: int = N_DAYS, seed: int = 0
) -> pd.DataFrame:
    """Demand paths of every item at every store (the layout the coupled env needs).

    Items cycle through :data:`DEPARTMENTS`, so each department is one supplier. An
    item's rate is shared by its stores, scaled by a store factor.
    """
    rng = np.random.default_rng(seed)
    base = synthetic_paths(n_pairs=1, n_days=n_days, seed=seed)
    stores = schema.M5_STORES[:n_stores]
    parts = []
    for i in range(n_items):
        dept = DEPARTMENTS[i % len(DEPARTMENTS)]
        rate = float(rng.uniform(0.5, 8.0))
        price = float(rng.uniform(1.0, 10.0))
        for j, store in enumerate(stores):
            r = rate * (0.6 + 0.8 * j / max(n_stores - 1, 1))
            weekday = np.asarray(pd.DatetimeIndex(base["date"]).day_of_week)
            mean = r * (1 + 0.2 * (weekday >= SATURDAY))
            parts.append(
                base.assign(
                    store_id=store,
                    item_id=f"{dept}_{i + 1:03d}",
                    dept_id=dept,
                    cat_id=dept.rsplit("_", 1)[0],
                    state_id=store[:2],
                    supplier_id=dept,
                    sell_price=np.float32(price),
                    demand_decensored=rng.poisson(mean).astype(np.float32),
                    forecast_mean=mean.astype(np.float32),
                    mu=np.float32(r * 1.057),
                )
            )
    paths: pd.DataFrame = pd.concat(parts, ignore_index=True)
    return paths
