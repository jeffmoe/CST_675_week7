"""A tiny dataset in the shape of the raw M5 files, with values tests can predict.

Layout: 2 states (CA, TX), 3 stores (CA_1, CA_2, TX_1), 2 categories (FOODS, HOBBIES),
3 departments, 6 items, 120 days starting 2011-01-29 (the real ``d_1``).

Planted features:

* ``LATE_ITEM`` is first priced in week ``LATE_INTRO_WEEK`` (week ``LATE_INTRO_WEEK_TX``
  at TX_1); before that it is "not yet on sale" and its sales are 0.
* ``STOCKOUT_ITEM`` at ``STOCKOUT_STORE`` has zero sales on ``STOCKOUT_DAYS`` even
  though it normally sells every day.
* ``PROMO_ITEM`` drops from ``PROMO_BASE_PRICE`` to ``PROMO_PRICE`` from week
  ``PROMO_WEEK`` on.
* SNAP days differ by state: CA on days 1-10 of the month, TX on 6-15, WI on 11-20.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

FIRST_DATE = dt.date(2011, 1, 29)
N_DAYS = 120
FIRST_WEEK = 11101

STORES = {"CA_1": "CA", "CA_2": "CA", "TX_1": "TX"}
ITEMS = {
    # item_id: (dept_id, cat_id, base daily level, base price)
    "FOODS_1_001": ("FOODS_1", "FOODS", 6, 2.00),
    "FOODS_1_002": ("FOODS_1", "FOODS", 0, 1.00),
    "FOODS_2_001": ("FOODS_2", "FOODS", 2, 3.50),
    "HOBBIES_1_001": ("HOBBIES_1", "HOBBIES", 4, 9.99),
    "HOBBIES_1_002": ("HOBBIES_1", "HOBBIES", 0, 5.00),
    "HOBBIES_1_003": ("HOBBIES_1", "HOBBIES", 1, 7.25),
}
SNAP_DAYS = {"CA": range(1, 11), "TX": range(6, 16), "WI": range(11, 21)}

LATE_ITEM = "HOBBIES_1_003"
LATE_INTRO_WEEK = 6  # 0-based week index of the first price row
LATE_INTRO_WEEK_TX = 8

STOCKOUT_ITEM = "FOODS_1_001"
STOCKOUT_STORE = "CA_1"
STOCKOUT_DAYS = range(40, 50)  # d values with planted zero sales

PROMO_ITEM = "FOODS_1_001"
PROMO_BASE_PRICE = 2.00
PROMO_PRICE = 1.50
PROMO_WEEK = 10

EVENTS = {
    10: ("SuperBowl", "Sporting", None, None),
    20: ("ValentinesDay", "Cultural", "Purim", "Religious"),
    75: ("Easter", "Cultural", None, None),
}

TRAIN_END = FIRST_DATE + dt.timedelta(days=89)  # d_90
HOLDOUT_START = FIRST_DATE + dt.timedelta(days=90)  # d_91
HOLDOUT_END = FIRST_DATE + dt.timedelta(days=N_DAYS - 1)  # d_120


def date_of(d: int) -> dt.date:
    """Calendar date of day ``d`` (``d_1`` is ``FIRST_DATE``)."""
    return FIRST_DATE + dt.timedelta(days=d - 1)


def week_index(d: int) -> int:
    """0-based week index of day ``d`` (weeks start on ``d_1``, a Saturday)."""
    return (d - 1) // 7


def intro_week(item_id: str, store_id: str) -> int:
    """First priced week of an item at a store."""
    if item_id != LATE_ITEM:
        return 0
    return LATE_INTRO_WEEK_TX if store_id == "TX_1" else LATE_INTRO_WEEK


def expected_sales(item_id: str, store_id: str, d: int) -> int:
    """The planted sales value of one series on day ``d``."""
    level = ITEMS[item_id][2]
    store_idx = list(STORES).index(store_id)
    if week_index(d) < intro_week(item_id, store_id):
        return 0
    if item_id == STOCKOUT_ITEM and store_id == STOCKOUT_STORE and d in STOCKOUT_DAYS:
        return 0
    if level == 0:
        return 1 if (d + store_idx) % 5 == 0 else 0
    return level + (d + store_idx) % 3


def expected_price(item_id: str, store_id: str, week: int) -> float | None:
    """The planted price for a week, or None if the item is not yet on sale."""
    if week < intro_week(item_id, store_id):
        return None
    if item_id == PROMO_ITEM and week >= PROMO_WEEK:
        return PROMO_PRICE
    return ITEMS[item_id][3]


@dataclass(frozen=True)
class M5Fixture:
    """The three raw tables, as they appear in the M5 CSV files."""

    calendar: pd.DataFrame
    sales: pd.DataFrame
    prices: pd.DataFrame

    def write(self, raw_dir: Path) -> Path:
        """Write the CSVs with the real M5 file names into ``raw_dir``."""
        raw_dir.mkdir(parents=True, exist_ok=True)
        self.calendar.to_csv(raw_dir / "calendar.csv", index=False)
        self.prices.to_csv(raw_dir / "sell_prices.csv", index=False)
        self.sales.to_csv(raw_dir / "sales_train_evaluation.csv", index=False)
        return raw_dir


def build_calendar(n_days: int = N_DAYS) -> pd.DataFrame:
    """Calendar rows for ``d_1`` .. ``d_<n_days>``."""
    rows = []
    for d in range(1, n_days + 1):
        date = date_of(d)
        name1, type1, name2, type2 = EVENTS.get(d, (None, None, None, None))
        rows.append(
            {
                "date": date.isoformat(),
                "wm_yr_wk": FIRST_WEEK + week_index(d),
                "weekday": date.strftime("%A"),
                "wday": (date.weekday() + 2) % 7 + 1,  # M5: Saturday = 1
                "month": date.month,
                "year": date.year,
                "d": f"d_{d}",
                "event_name_1": name1,
                "event_type_1": type1,
                "event_name_2": name2,
                "event_type_2": type2,
                **{f"snap_{state}": int(date.day in days) for state, days in SNAP_DAYS.items()},
            }
        )
    return pd.DataFrame(rows)


def build_sales(n_days: int = N_DAYS) -> pd.DataFrame:
    """Wide sales rows in the ``sales_train_evaluation.csv`` layout."""
    rows = []
    for store_id, state_id in STORES.items():
        for item_id, (dept_id, cat_id, _, _) in ITEMS.items():
            row: dict[str, object] = {
                "id": f"{item_id}_{store_id}_evaluation",
                "item_id": item_id,
                "dept_id": dept_id,
                "cat_id": cat_id,
                "store_id": store_id,
                "state_id": state_id,
            }
            row.update(
                {f"d_{d}": expected_sales(item_id, store_id, d) for d in range(1, n_days + 1)}
            )
            rows.append(row)
    return pd.DataFrame(rows)


def build_prices(n_days: int = N_DAYS) -> pd.DataFrame:
    """Weekly price rows in the ``sell_prices.csv`` layout."""
    n_weeks = week_index(n_days) + 1
    rows = [
        {
            "store_id": store_id,
            "item_id": item_id,
            "wm_yr_wk": FIRST_WEEK + week,
            "sell_price": price,
        }
        for store_id in STORES
        for item_id in ITEMS
        for week in range(n_weeks)
        if (price := expected_price(item_id, store_id, week)) is not None
    ]
    return pd.DataFrame(rows)


def build_m5(n_days: int = N_DAYS) -> M5Fixture:
    """Build the full fixture."""
    return M5Fixture(
        calendar=build_calendar(n_days), sales=build_sales(n_days), prices=build_prices(n_days)
    )


def expected_rows() -> int:
    """Rows the prepared long table should hold (all series-days on sale)."""
    total = 0
    for store_id in STORES:
        for item_id in ITEMS:
            first_day = intro_week(item_id, store_id) * 7 + 1
            total += N_DAYS - first_day + 1
    return total


def expected_dropped() -> int:
    """Not-yet-on-sale rows prepare should drop."""
    return len(STORES) * len(ITEMS) * N_DAYS - expected_rows()


def total_sales_matrix() -> np.ndarray:
    """Planted sales as an array of shape (stores, items, days)."""
    return np.array(
        [[[expected_sales(i, s, d) for d in range(1, N_DAYS + 1)] for i in ITEMS] for s in STORES]
    )
