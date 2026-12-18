"""Turn the raw M5 CSVs into one long, typed table (plan Sections 1.3 and 2.2).

Output: ``<processed_dir>/m5_long/store_id=<store>/part-0.parquet``, one row per store,
item and day the item was on sale. Columns are listed in
:data:`rl_inventory.data.schema.LONG_COLUMNS`.

Steps, applied one store at a time so memory stays bounded on the full data:

1. Melt ``sales_train_evaluation`` from wide (``d_1`` .. ``d_1941``) to long.
2. Join the calendar, keeping a single ``snap`` column picked by the store's state.
3. Join weekly prices by ``wm_yr_wk``. Rows before an item's first price are "not yet
   on sale" and are dropped. Add ``price_change_vs_4wk``.
4. Add ``supplier_id`` from the configured hierarchy level (``dept_id`` by default),
   an assumption because M5 has no supplier data.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from rl_inventory.data import schema

logger = logging.getLogger(__name__)

SupplierLevel = Literal["dept_id", "cat_id"]

_REPLACE_ATTEMPTS = 5
_REPLACE_BACKOFF_S = 0.2


class PrepareError(RuntimeError):
    """Raised when raw inputs are missing or inconsistent."""


@dataclass
class PrepareSummary:
    """Row counts from a prepare run, written to ``prepare_summary.json``."""

    rows_by_store: dict[str, int] = field(default_factory=dict)
    not_on_sale_dropped: int = 0
    price_gaps_filled: int = 0
    supplier_level: str = "dept_id"
    n_suppliers: int = 0

    @property
    def total_rows(self) -> int:
        """Rows written across all stores."""
        return sum(self.rows_by_store.values())


# --- reading ------------------------------------------------------------------------


def read_calendar(path: Path) -> pd.DataFrame:
    """Read ``calendar.csv`` with compact dtypes and an integer ``d``."""
    cal = pd.read_csv(path)
    cal["d"] = day_number(cal["d"])
    cal["date"] = pd.to_datetime(cal["date"])
    for col in schema.EVENT_COLUMNS:
        cal[col] = cal[col].astype("category")
    cal["weekday"] = cal["weekday"].astype("category")
    cal["wm_yr_wk"] = cal["wm_yr_wk"].astype(np.int16)
    cal["month"] = cal["month"].astype(np.int8)
    cal["year"] = cal["year"].astype(np.int16)
    for col in [c for c in cal.columns if c.startswith(schema.SNAP_PREFIX)]:
        cal[col] = cal[col].astype(np.int8)
    ordered: pd.DataFrame = cal.sort_values("d", ignore_index=True)
    return ordered


def read_sales(path: Path) -> pd.DataFrame:
    """Read ``sales_train_evaluation.csv`` with categorical ids and int16 day columns."""
    header = pd.read_csv(path, nrows=0).columns
    dtypes: dict[str, str] = {c: "int16" for c in header if c.startswith(schema.DAY_PREFIX)}
    dtypes.update(dict.fromkeys(schema.SALES_ID_COLUMNS, "category"))
    frame: pd.DataFrame = pd.read_csv(path, dtype=dtypes)
    return frame


def read_prices(path: Path) -> pd.DataFrame:
    """Read ``sell_prices.csv`` with compact dtypes."""
    frame: pd.DataFrame = pd.read_csv(
        path,
        dtype={"store_id": "category", "item_id": "category", "wm_yr_wk": "int16"},
    ).astype({"sell_price": np.float32})
    return frame


def day_number(d: pd.Series) -> pd.Series:
    """Convert M5 day labels such as ``"d_17"`` to integers (int16)."""
    return d.str.removeprefix(schema.DAY_PREFIX).astype(np.int16)


# --- transformation -----------------------------------------------------------------


def melt_sales(wide: pd.DataFrame) -> pd.DataFrame:
    """Melt wide sales (one ``d_<n>`` column per day) to one row per series and day.

    Output columns: the hierarchy ids, ``d`` (int16) and ``sales`` (int16). Rows are
    ordered by series (input order), then day.
    """
    day_cols = [c for c in wide.columns if c.startswith(schema.DAY_PREFIX)]
    if not day_cols:
        msg = "sales table has no d_<n> day columns"
        raise PrepareError(msg)
    days = day_number(pd.Series(day_cols)).to_numpy()
    n_series, n_days = len(wide), len(day_cols)
    series_idx = np.repeat(np.arange(n_series), n_days)
    out = {
        col: wide[col].take(series_idx).reset_index(drop=True)
        for col in schema.SALES_ID_COLUMNS
        if col in wide.columns
    }
    out["d"] = pd.Series(np.tile(days, n_series), dtype=np.int16)
    out["sales"] = pd.Series(wide[day_cols].to_numpy(dtype=np.int16).ravel())
    frame: pd.DataFrame = pd.DataFrame(out)
    return frame


def calendar_for_state(calendar: pd.DataFrame, state_id: str) -> pd.DataFrame:
    """Calendar features for one state, with ``snap_<state>`` renamed to ``snap``.

    Raises:
        PrepareError: If the calendar has no SNAP column for ``state_id``.
    """
    snap_col = f"{schema.SNAP_PREFIX}{state_id}"
    if snap_col not in calendar.columns:
        msg = f"calendar has no {snap_col} column for state {state_id!r}"
        raise PrepareError(msg)
    keep = ["d", "date", "wm_yr_wk", "weekday", "month", "year", *schema.EVENT_COLUMNS]
    cal: pd.DataFrame = calendar[keep].assign(snap=calendar[snap_col].astype(np.int8))
    return cal


def join_calendar(long: pd.DataFrame, calendar: pd.DataFrame) -> pd.DataFrame:
    """Join calendar features onto a single-state long table by ``d``.

    Raises:
        PrepareError: If the table spans several states or a day is not in the calendar.
    """
    states = long["state_id"].unique()
    if len(states) != 1:
        msg = f"join_calendar expects one state, got {sorted(map(str, states))}"
        raise PrepareError(msg)
    cal = calendar_for_state(calendar, str(states[0]))
    missing = np.setdiff1d(long["d"].unique(), cal["d"].to_numpy())
    if missing.size:
        msg = f"{missing.size} day(s) missing from the calendar, first d_{missing[0]}"
        raise PrepareError(msg)
    joined: pd.DataFrame = long.merge(cal, on="d", how="left", validate="many_to_one")
    return joined


def add_price_change(prices: pd.DataFrame, window_weeks: int) -> pd.DataFrame:
    """Add ``price_change_vs_4wk`` = price / trailing mean price - 1, per store-item.

    The trailing mean covers the current week and up to ``window_weeks - 1`` earlier
    priced weeks; an item's first week therefore has a change of 0.
    """
    out: pd.DataFrame = prices.sort_values(["store_id", "item_id", "wm_yr_wk"], ignore_index=True)
    price = out["sell_price"].astype(np.float64)
    grouped = price.groupby([out["store_id"], out["item_id"]], observed=True)
    cumsum = grouped.cumsum()
    lagged = cumsum.groupby([out["store_id"], out["item_id"]], observed=True).shift(window_weeks)
    window_sum = cumsum - lagged.fillna(0.0)
    count = np.minimum(grouped.cumcount().to_numpy() + 1, window_weeks)
    out["price_change_vs_4wk"] = (price / (window_sum / count) - 1.0).astype(np.float32)
    return out


def join_prices(long: pd.DataFrame, prices: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Join weekly prices onto a long table and drop rows before each item's first price.

    Weeks after an item's first price that have no price row are forward-filled from
    the previous priced week (none exist in the published M5 data, but the count is
    reported so a different extract cannot hide them).

    Args:
        long: Long table with ``store_id``, ``item_id``, ``d`` and ``wm_yr_wk``.
        prices: Output of :func:`add_price_change`.

    Returns:
        The joined table, the number of not-yet-on-sale rows dropped, and the number of
        gap rows forward-filled.
    """
    cols = ["store_id", "item_id", "wm_yr_wk", "sell_price", "price_change_vs_4wk"]
    joined = long.merge(
        prices[cols], on=["store_id", "item_id", "wm_yr_wk"], how="left", validate="many_to_one"
    )
    joined = joined.sort_values(["store_id", "item_id", "d"], ignore_index=True)
    keys = [joined["store_id"], joined["item_id"]]
    on_sale = joined["sell_price"].notna().astype(np.int8).groupby(keys, observed=True).cummax() > 0
    dropped = int((~on_sale).sum())
    joined = joined.loc[on_sale].reset_index(drop=True)
    gaps = joined["sell_price"].isna()
    n_gaps = int(gaps.sum())
    if n_gaps:
        keys = [joined["store_id"], joined["item_id"]]
        for col in ("sell_price", "price_change_vs_4wk"):
            joined[col] = joined[col].groupby(keys, observed=True).ffill()
        joined.loc[gaps, "price_change_vs_4wk"] = np.float32(0.0)
        logger.warning("forward-filled %d price gap row(s) after first sale", n_gaps)
    return joined, dropped, n_gaps


def add_supplier(long: pd.DataFrame, level: SupplierLevel) -> pd.DataFrame:
    """Add ``supplier_id`` as a copy of the hierarchy column ``level``."""
    out: pd.DataFrame = long.assign(supplier_id=long[level].astype("category"))
    return out


def _categorical(values: pd.Series) -> pd.CategoricalDtype:
    return pd.CategoricalDtype(sorted(values.dropna().astype(str).unique()))


def apply_dtypes(frame: pd.DataFrame, dtypes: dict[str, pd.CategoricalDtype]) -> pd.DataFrame:
    """Cast the columns of ``frame`` named in ``dtypes`` to those categorical dtypes."""
    out: pd.DataFrame = frame.copy()
    for col, dtype in dtypes.items():
        if col not in out.columns:
            continue
        series = out[col]
        if isinstance(series.dtype, pd.CategoricalDtype):
            out[col] = series.cat.set_categories(dtype.categories)
        else:
            out[col] = series.astype(dtype)
    return out


def prepare_store(
    wide: pd.DataFrame,
    calendar: pd.DataFrame,
    prices: pd.DataFrame,
    supplier_level: SupplierLevel,
    dtypes: dict[str, pd.CategoricalDtype],
) -> tuple[pd.DataFrame, int, int]:
    """Build the long table for the wide sales rows of one store.

    Args:
        wide: Rows of ``sales_train_evaluation`` for one store.
        calendar: Output of :func:`read_calendar`.
        prices: Output of :func:`add_price_change` (any stores; filtered here).
        supplier_level: Hierarchy column used as the supplier.
        dtypes: Shared categorical dtypes so every partition has the same categories.

    Returns:
        The typed long table and the dropped and forward-filled row counts.
    """
    long = melt_sales(wide)
    long = join_calendar(long, calendar)
    store_ids = long["store_id"].unique()
    store_prices = prices[prices["store_id"].isin(store_ids)]
    long, dropped, gaps = join_prices(long, store_prices)
    long = apply_dtypes(add_supplier(long, supplier_level), dtypes)
    return long[list(schema.LONG_COLUMNS)], dropped, gaps


def shared_dtypes(
    sales: pd.DataFrame, calendar: pd.DataFrame, supplier_level: SupplierLevel
) -> dict[str, pd.CategoricalDtype]:
    """Categorical dtypes built from the full tables, so partitions agree."""
    dtypes = {col: _categorical(sales[col]) for col in schema.SALES_ID_COLUMNS}
    dtypes["supplier_id"] = dtypes[supplier_level]
    for col in ("weekday", *schema.EVENT_COLUMNS):
        dtypes[col] = _categorical(calendar[col])
    return dtypes


def write_partition(frame: pd.DataFrame, processed_root: Path, store_id: str) -> Path:
    """Write one store's rows to ``store_id=<store>/part-0.parquet`` under ``processed_root``.

    The store column is carried by the directory name (hive partitioning), not the file.
    """
    out_dir = processed_root / f"{schema.PARTITION_COLUMN}={store_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / schema.PART_FILE
    frame.drop(columns=[schema.PARTITION_COLUMN]).to_parquet(path, index=False)
    return path


def replace_file(src: Path, dst: Path) -> None:
    """Atomically move ``src`` over ``dst``, retrying briefly if the file is locked.

    Windows can hold a just-written file open for a moment (indexers, antivirus), which
    makes ``os.replace`` fail with ``PermissionError``.
    """
    for attempt in range(1, _REPLACE_ATTEMPTS + 1):
        try:
            os.replace(src, dst)
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS:
                raise
            time.sleep(_REPLACE_BACKOFF_S * attempt)
        else:
            return


def publish_partitions(staging_root: Path, final_root: Path) -> None:
    """Move every staged partition file into ``final_root`` and drop stale partitions."""
    staged = {p.parent.name: p for p in staging_root.glob(f"*/{schema.PART_FILE}")}
    for name, src in sorted(staged.items()):
        dst_dir = final_root / name
        dst_dir.mkdir(parents=True, exist_ok=True)
        replace_file(src, dst_dir / schema.PART_FILE)
    if final_root.is_dir():
        for old in final_root.iterdir():
            if old.name in staged:
                continue
            if old.is_dir():
                shutil.rmtree(old)
            else:
                old.unlink()
    shutil.rmtree(staging_root, ignore_errors=True)


def prepare(
    raw_dir: Path,
    processed_dir: Path,
    supplier_level: SupplierLevel,
    price_window_weeks: int,
) -> PrepareSummary:
    """Run the full prepare step and write the partitioned long table.

    Every partition is first written to a staging directory and moved into place only
    after all stores succeed, so a failed run leaves the previous table untouched.

    Raises:
        PrepareError: If a raw file is missing or the inputs are inconsistent.
    """
    paths = {
        name: raw_dir / name
        for name in (schema.CALENDAR_FILE, schema.PRICES_FILE, schema.SALES_FILE)
    }
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        msg = f"raw file(s) missing: {missing}; run `rl-inventory data download` first"
        raise PrepareError(msg)

    logger.info("reading raw M5 files from %s", raw_dir)
    calendar = read_calendar(paths[schema.CALENDAR_FILE])
    sales = read_sales(paths[schema.SALES_FILE])
    prices = add_price_change(read_prices(paths[schema.PRICES_FILE]), price_window_weeks)
    dtypes = shared_dtypes(sales, calendar, supplier_level)
    sales, prices, calendar = (apply_dtypes(t, dtypes) for t in (sales, prices, calendar))
    n_suppliers = len(dtypes["supplier_id"].categories)
    logger.info(
        "assumption: supplier_id = %s (M5 has no supplier data; %d suppliers); see docs/data.md",
        supplier_level,
        n_suppliers,
    )

    summary = PrepareSummary(supplier_level=supplier_level, n_suppliers=n_suppliers)
    final_root = schema.long_table_dir(processed_dir)
    tmp_root = final_root.with_name(final_root.name + ".tmp")
    shutil.rmtree(tmp_root, ignore_errors=True)
    for store_id in sorted(map(str, sales["store_id"].unique())):
        wide = sales[sales["store_id"] == store_id]
        frame, dropped, gaps = prepare_store(wide, calendar, prices, supplier_level, dtypes)
        write_partition(frame, tmp_root, store_id)
        summary.rows_by_store[store_id] = len(frame)
        summary.not_on_sale_dropped += dropped
        summary.price_gaps_filled += gaps
        logger.info(
            "store %s: %d rows written, %d not-yet-on-sale rows dropped",
            store_id,
            len(frame),
            dropped,
        )

    publish_partitions(tmp_root, final_root)
    (processed_dir / schema.SUMMARY_FILE).write_text(
        json.dumps({**asdict(summary), "total_rows": summary.total_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info(
        "prepared %d rows for %d stores in %s (%d not-yet-on-sale rows dropped)",
        summary.total_rows,
        len(summary.rows_by_store),
        final_root,
        summary.not_on_sale_dropped,
    )
    return summary


def load_long(
    processed_dir: Path,
    stores: list[str] | None = None,
    items: list[str] | None = None,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    """Read the processed long table, optionally filtered by store and item.

    Raises:
        PrepareError: If the table has not been prepared yet.
    """
    root = schema.long_table_dir(processed_dir)
    if not root.is_dir():
        msg = f"{root} not found; run `rl-inventory data prepare` first"
        raise PrepareError(msg)
    filters: list[tuple[str, str, list[str]]] = []
    if stores is not None:
        filters.append((schema.PARTITION_COLUMN, "in", stores))
    if items is not None:
        filters.append(("item_id", "in", items))
    frame = pd.read_parquet(
        root,
        engine="pyarrow",
        columns=columns,
        filters=filters or None,
    )
    # Parquet keeps categories, except for a column with no non-null values (it comes
    # back as object) and the hive partition column; restore both.
    for col in schema.CATEGORICAL_COLUMNS:
        if col in frame.columns and not isinstance(frame[col].dtype, pd.CategoricalDtype):
            frame[col] = frame[col].astype("category")
    ordered = [c for c in schema.LONG_COLUMNS if c in frame.columns]
    result: pd.DataFrame = frame[ordered]
    return result


def list_stores(processed_dir: Path) -> list[str]:
    """Store ids that have a partition in the processed long table."""
    root = schema.long_table_dir(processed_dir)
    prefix = f"{schema.PARTITION_COLUMN}="
    return sorted(p.name.removeprefix(prefix) for p in root.glob(f"{prefix}*") if p.is_dir())
