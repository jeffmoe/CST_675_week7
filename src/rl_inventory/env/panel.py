"""Store-item demand inputs on a common date axis, as numpy arrays.

The simulator steps every pair through the same calendar days, so it reads the demand
model's output (``demand_paths.parquet``) as a panel: one row per store-item pair and
one column per day. Days on which a pair was not on sale hold NaN.
"""

from __future__ import annotations

import datetime as dt
import warnings
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd

from rl_inventory.data import schema

FloatArray = npt.NDArray[np.float64]

PANEL_COLUMNS = (
    "store_id",
    "item_id",
    "dept_id",
    "cat_id",
    "date",
    "event_type_1",
    "event_type_2",
    "snap",
    "sell_price",
    "price_change_vs_4wk",
    "demand_decensored",
    "forecast_mean",
    "dispersion",
    "mu",
)
"""Columns of the demand paths the panel needs (``supplier_id`` is optional)."""


class PanelError(ValueError):
    """Raised when the demand paths cannot be arranged as a panel."""


@dataclass(frozen=True)
class PairPanel:
    """Daily inputs of N store-item pairs over T consecutive days.

    Attributes:
        dates: The T days, ``datetime64[D]``.
        store_id, item_id, dept_id, cat_id, supplier_id: Ids of each pair, shape (N,).
        forecast_mean: Demand model mean, ``mu_hat`` of plan 2.3, shape (N, T).
        dispersion: Negative binomial ``alpha``, shape (N, T).
        demand: Historical de-censored demand, shape (N, T).
        snap: SNAP flag for the pair's state, shape (N, T).
        sell_price: Weekly price, shape (N, T).
        price_change: ``price_change_vs_4wk``, shape (N, T).
        events: Whether each M5 event type occurs on each day, shape (T, E).
        mu: Mean de-censored daily demand over training, shape (N,).
        unit_price: Price ``p_i`` used by the cost rates, shape (N,).
    """

    dates: npt.NDArray[np.datetime64]
    store_id: npt.NDArray[np.str_]
    item_id: npt.NDArray[np.str_]
    dept_id: npt.NDArray[np.str_]
    cat_id: npt.NDArray[np.str_]
    supplier_id: npt.NDArray[np.str_]
    forecast_mean: FloatArray
    dispersion: FloatArray
    demand: FloatArray
    snap: FloatArray
    sell_price: FloatArray
    price_change: FloatArray
    events: npt.NDArray[np.bool_]
    mu: FloatArray
    unit_price: FloatArray

    @property
    def n_pairs(self) -> int:
        """Number of store-item pairs N."""
        return len(self.store_id)

    @property
    def n_days(self) -> int:
        """Number of days T."""
        return len(self.dates)

    def offset(self, date: dt.date) -> int:
        """Days from the panel's first day to ``date`` (may fall outside the panel)."""
        return int((np.datetime64(date, "D") - self.dates[0]).astype(np.int64))

    def day_index(self, date: dt.date) -> int:
        """Column of ``date``.

        Raises:
            PanelError: If the date is outside the panel.
        """
        index = self.offset(date)
        if not 0 <= index < self.n_days:
            msg = f"{date} is outside the panel ({self.dates[0]} to {self.dates[-1]})"
            raise PanelError(msg)
        return index

    def first_valid_day(self) -> npt.NDArray[np.int64]:
        """First day with a forecast, per pair (``n_days`` if none)."""
        valid = ~np.isnan(self.forecast_mean)
        first = np.where(valid.any(axis=1), valid.argmax(axis=1), self.n_days)
        result: npt.NDArray[np.int64] = first.astype(np.int64)
        return result

    def select(self, pairs: npt.ArrayLike) -> PairPanel:
        """Panel of a subset of pairs (indices or a boolean mask)."""
        idx = np.asarray(pairs)
        return PairPanel(
            dates=self.dates,
            store_id=self.store_id[idx],
            item_id=self.item_id[idx],
            dept_id=self.dept_id[idx],
            cat_id=self.cat_id[idx],
            supplier_id=self.supplier_id[idx],
            forecast_mean=self.forecast_mean[idx],
            dispersion=self.dispersion[idx],
            demand=self.demand[idx],
            snap=self.snap[idx],
            sell_price=self.sell_price[idx],
            price_change=self.price_change[idx],
            events=self.events,
            mu=self.mu[idx],
            unit_price=self.unit_price[idx],
        )


def _event_matrix(frame: pd.DataFrame, day: npt.NDArray[np.int64], n_days: int) -> np.ndarray:
    events = np.zeros((n_days, len(schema.M5_EVENT_TYPES)), dtype=bool)
    for col in ("event_type_1", "event_type_2"):
        values = frame[col].astype(object).to_numpy()
        for e, name in enumerate(schema.M5_EVENT_TYPES):
            events[day[values == name], e] = True
    return events


def panel_from_paths(frame: pd.DataFrame, train_start: dt.date, train_end: dt.date) -> PairPanel:
    """Arrange demand paths (``rl-inventory demand fit`` output) as a panel.

    ``unit_price`` is each pair's median ``sell_price`` over the training window (over
    all its days if it has none there), so cost rates stay fixed within an episode.

    Raises:
        PanelError: If columns are missing, a row is duplicated or a price is invalid.
    """
    missing = [c for c in PANEL_COLUMNS if c not in frame.columns]
    if missing:
        msg = f"demand paths lack columns {missing}; rerun `rl-inventory demand fit`"
        raise PanelError(msg)
    if frame.empty:
        msg = "demand paths are empty"
        raise PanelError(msg)
    keys = frame[list(schema.SERIES_KEYS)].astype(str)
    pair_codes, pair_index = pd.factorize(pd.MultiIndex.from_frame(keys), sort=True)
    dates = pd.to_datetime(frame["date"]).to_numpy(dtype="datetime64[D]")
    first = dates.min()
    day = (dates - first).astype(np.int64)
    n_pairs, n_days = len(pair_index), int(day.max()) + 1
    if pd.Series(pair_codes * n_days + day).duplicated().any():
        msg = "demand paths have more than one row per store, item and date"
        raise PanelError(msg)

    def grid(col: str) -> FloatArray:
        out = np.full((n_pairs, n_days), np.nan)
        out[pair_codes, day] = frame[col].to_numpy(dtype=np.float64)
        return out

    def ids(col: str) -> npt.NDArray[np.str_]:
        out = np.empty(n_pairs, dtype=object)
        out[pair_codes] = frame[col].astype(str).to_numpy()
        return out.astype(str)

    price = grid("sell_price")
    in_train = (np.arange(n_days) >= (np.datetime64(train_start, "D") - first).astype(int)) & (
        np.arange(n_days) <= (np.datetime64(train_end, "D") - first).astype(int)
    )
    with warnings.catch_warnings():  # pairs with no price give an "All-NaN slice" warning
        warnings.simplefilter("ignore", RuntimeWarning)
        train_price = np.nanmedian(np.where(in_train, price, np.nan), axis=1)
        all_price = np.nanmedian(price, axis=1)
    unit_price = np.where(np.isnan(train_price), all_price, train_price)
    if np.any(~np.isfinite(unit_price)) or np.any(unit_price <= 0):
        msg = "every pair needs a positive price to set its cost rates"
        raise PanelError(msg)
    mu = np.zeros(n_pairs)
    mu[pair_codes] = frame["mu"].to_numpy(dtype=np.float64)
    supplier = ids("supplier_id") if "supplier_id" in frame.columns else ids("dept_id")
    return PairPanel(
        dates=first + np.arange(n_days).astype("timedelta64[D]"),
        store_id=np.asarray([k[0] for k in pair_index], dtype=str),
        item_id=np.asarray([k[1] for k in pair_index], dtype=str),
        dept_id=ids("dept_id"),
        cat_id=ids("cat_id"),
        supplier_id=supplier,
        forecast_mean=grid("forecast_mean"),
        dispersion=grid("dispersion"),
        demand=grid("demand_decensored"),
        snap=grid("snap"),
        sell_price=price,
        price_change=grid("price_change_vs_4wk"),
        events=_event_matrix(frame, day, n_days),
        mu=mu,
        unit_price=unit_price,
    )
