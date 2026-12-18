"""Column names and file layout of the raw and processed M5 data.

These are facts about the dataset and the on-disk format, not modelling assumptions,
so they live in code rather than in ``configs/base.yaml``.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path

M5_FIRST_DATE = dt.date(2011, 1, 29)
"""Date of ``d_1`` in the M5 calendar."""

CALENDAR_FILE = "calendar.csv"
PRICES_FILE = "sell_prices.csv"
SALES_FILE = "sales_train_evaluation.csv"

SALES_ID_COLUMNS = ("item_id", "dept_id", "cat_id", "store_id", "state_id")
"""Hierarchy columns of ``sales_train_evaluation.csv`` kept in the long table."""

DAY_PREFIX = "d_"

EVENT_COLUMNS = ("event_name_1", "event_type_1", "event_name_2", "event_type_2")
SNAP_PREFIX = "snap_"

LONG_TABLE = "m5_long"
"""Directory under ``processed_dir`` holding the long table, partitioned by store."""

PARTITION_COLUMN = "store_id"
PART_FILE = "part-0.parquet"
SUMMARY_FILE = "prepare_summary.json"
SAMPLES_DIR = "samples"
SAMPLE_ITEMS_FILE = "items.parquet"
SAMPLE_SUMMARY_FILE = "sample_summary.json"

LONG_COLUMNS = (
    "store_id",
    "item_id",
    "dept_id",
    "cat_id",
    "state_id",
    "supplier_id",
    "d",
    "date",
    "wm_yr_wk",
    "weekday",
    "month",
    "year",
    *EVENT_COLUMNS,
    "snap",
    "sell_price",
    "price_change_vs_4wk",
    "sales",
)
"""Column order of the processed long table."""

CATEGORICAL_COLUMNS = (
    "store_id",
    "item_id",
    "dept_id",
    "cat_id",
    "state_id",
    "supplier_id",
    "weekday",
    *EVENT_COLUMNS,
)
"""Columns stored as pandas categoricals (dictionary-encoded in Parquet)."""

M5_STORES = ("CA_1", "CA_2", "CA_3", "CA_4", "TX_1", "TX_2", "TX_3", "WI_1", "WI_2", "WI_3")
M5_CATEGORIES = ("FOODS", "HOBBIES", "HOUSEHOLD")
M5_DEPARTMENTS = (
    "FOODS_1",
    "FOODS_2",
    "FOODS_3",
    "HOBBIES_1",
    "HOBBIES_2",
    "HOUSEHOLD_1",
    "HOUSEHOLD_2",
)
M5_EVENT_TYPES = ("Cultural", "National", "Religious", "Sporting")
"""Vocabularies of the M5 hierarchy and calendar; the observation one-hots use them."""

SERIES_KEYS = ("store_id", "item_id")
ROW_KEYS = ("store_id", "item_id", "date")


def long_table_dir(processed_dir: Path) -> Path:
    """Root of the partitioned long table."""
    return processed_dir / LONG_TABLE


def partition_dir(processed_dir: Path, store_id: str) -> Path:
    """Hive-style partition directory for one store."""
    return long_table_dir(processed_dir) / f"{PARTITION_COLUMN}={store_id}"
