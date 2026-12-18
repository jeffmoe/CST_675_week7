"""Schema and invariant checks on the processed long table.

Every check runs, and :class:`DataValidationError` lists all failures at once, so one
run shows everything that needs fixing.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from rl_inventory.data import schema
from rl_inventory.data.prepare import list_stores, load_long

logger = logging.getLogger(__name__)

_MAX_EXAMPLES = 3
_KindCheck = Callable[[pd.Series], bool]


class DataValidationError(ValueError):
    """Raised when the processed data breaks the schema or an invariant.

    Attributes:
        failures: One human-readable line per failed check.
    """

    def __init__(self, failures: Iterable[str]) -> None:
        self.failures: tuple[str, ...] = tuple(failures)
        lines = "\n".join(f"  - {f}" for f in self.failures)
        super().__init__(f"{len(self.failures)} data validation failure(s):\n{lines}")


@dataclass(frozen=True)
class ValidationReport:
    """Counts from a successful validation."""

    rows: int
    series: int
    stores: int


def _is_int(s: pd.Series) -> bool:
    return pd.api.types.is_integer_dtype(s)


def _is_float(s: pd.Series) -> bool:
    return pd.api.types.is_float_dtype(s)


def _is_cat(s: pd.Series) -> bool:
    return isinstance(s.dtype, pd.CategoricalDtype)


def _is_datetime(s: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(s)


EXPECTED_KINDS: dict[str, tuple[str, _KindCheck]] = {
    "store_id": ("category", _is_cat),
    "item_id": ("category", _is_cat),
    "dept_id": ("category", _is_cat),
    "cat_id": ("category", _is_cat),
    "state_id": ("category", _is_cat),
    "supplier_id": ("category", _is_cat),
    "d": ("integer", _is_int),
    "date": ("datetime", _is_datetime),
    "wm_yr_wk": ("integer", _is_int),
    "weekday": ("category", _is_cat),
    "month": ("integer", _is_int),
    "year": ("integer", _is_int),
    "event_name_1": ("category", _is_cat),
    "event_type_1": ("category", _is_cat),
    "event_name_2": ("category", _is_cat),
    "event_type_2": ("category", _is_cat),
    "snap": ("integer", _is_int),
    "sell_price": ("float", _is_float),
    "price_change_vs_4wk": ("float", _is_float),
    "sales": ("integer", _is_int),
}
"""Expected kind of every column in :data:`schema.LONG_COLUMNS`."""

NON_NULL = ("store_id", "item_id", "d", "date", "snap", "sell_price", "sales")


def _examples(frame: pd.DataFrame, mask: pd.Series | np.ndarray, cols: list[str]) -> str:
    rows = frame.loc[mask, cols].head(_MAX_EXAMPLES)
    return "; ".join(", ".join(f"{c}={row[c]}" for c in cols) for _, row in rows.iterrows())


def check_schema(frame: pd.DataFrame) -> list[str]:
    """Missing columns, wrong dtypes and nulls in required columns."""
    failures = [f"missing column {c!r}" for c in schema.LONG_COLUMNS if c not in frame.columns]
    for col, (kind, test) in EXPECTED_KINDS.items():
        if col in frame.columns and not test(frame[col]):
            failures.append(f"column {col!r} should be {kind}, got {frame[col].dtype}")
    for col in NON_NULL:
        if col in frame.columns:
            n_null = int(frame[col].isna().sum())
            if n_null:
                failures.append(f"column {col!r} has {n_null} null value(s)")
    return failures


def check_invariants(frame: pd.DataFrame) -> list[str]:
    """Value checks: sales, prices, SNAP, uniqueness and contiguous dates per series."""
    failures: list[str] = []
    keys = list(schema.SERIES_KEYS)
    have = set(frame.columns)

    if "sales" in have:
        neg = frame["sales"] < 0
        if neg.any():
            failures.append(
                f"{int(neg.sum())} row(s) with negative sales, e.g. "
                + _examples(frame, neg, [*keys, "date", "sales"])
            )
    if "sell_price" in have:
        bad = ~(frame["sell_price"] > 0) & frame["sell_price"].notna()
        if bad.any():
            failures.append(
                f"{int(bad.sum())} row(s) with non-positive price, e.g. "
                + _examples(frame, bad, [*keys, "date", "sell_price"])
            )
    if "snap" in have:
        bad = ~frame["snap"].isin([0, 1]) & frame["snap"].notna()
        if bad.any():
            values = sorted(map(int, frame.loc[bad, "snap"].unique()))
            failures.append(f"{int(bad.sum())} row(s) with snap not in {{0, 1}}: {values}")

    if not {*schema.ROW_KEYS} <= have:
        return failures
    dup = frame.duplicated(list(schema.ROW_KEYS), keep=False)
    if dup.any():
        failures.append(
            f"{int(dup.sum())} row(s) share a (store_id, item_id, date), e.g. "
            + _examples(frame, dup, list(schema.ROW_KEYS))
        )
    dates = frame[[*keys, "date"]].dropna().drop_duplicates()
    span = dates.groupby(keys, observed=True)["date"].agg(["min", "max", "count"])
    expected = (span["max"] - span["min"]).dt.days + 1
    gappy = span[expected != span["count"]]
    if len(gappy):
        sample = ", ".join("/".join(map(str, idx)) for idx in gappy.index[:_MAX_EXAMPLES])
        failures.append(f"{len(gappy)} series with non-contiguous dates, e.g. {sample}")
    return failures


def validate_frame(frame: pd.DataFrame) -> ValidationReport:
    """Validate one long-format frame.

    Raises:
        DataValidationError: Listing every failed check.
    """
    failures = check_schema(frame) + check_invariants(frame)
    if failures:
        raise DataValidationError(failures)
    keys = [c for c in schema.SERIES_KEYS if c in frame.columns]
    series = len(frame[keys].drop_duplicates()) if keys else 0
    stores = frame["store_id"].nunique() if "store_id" in frame.columns else 0
    return ValidationReport(rows=len(frame), series=series, stores=stores)


def validate_processed(processed_dir: Path) -> ValidationReport:
    """Validate the processed long table one store partition at a time.

    Uniqueness and contiguity are per series and the store is the partition key, so
    checking partitions separately is complete.

    Raises:
        DataValidationError: Listing every failure, prefixed by store.
        rl_inventory.data.prepare.PrepareError: If the table does not exist.
    """
    stores = list_stores(processed_dir)
    if not stores:
        load_long(processed_dir)  # raises PrepareError if the table directory is absent
        raise DataValidationError([f"no store partitions under {processed_dir}"])
    failures: list[str] = []
    rows = series = 0
    for store in stores:
        frame = load_long(processed_dir, stores=[store])
        try:
            report = validate_frame(frame)
        except DataValidationError as exc:
            failures.extend(f"[{store}] {f}" for f in exc.failures)
            continue
        rows += report.rows
        series += report.series
        logger.info("store %s: %d rows, %d series OK", store, report.rows, report.series)
    if failures:
        raise DataValidationError(failures)
    report = ValidationReport(rows=rows, series=series, stores=len(stores))
    logger.info(
        "validated %d rows, %d series across %d stores", report.rows, report.series, len(stores)
    )
    return report
