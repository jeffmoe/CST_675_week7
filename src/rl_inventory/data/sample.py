"""Velocity segments and a stratified item sample (plan Section 4.1).

Velocity is an item's mean daily sales over the training window, averaged over every
store-day it was on sale. Items are segmented into slow, medium and fast, then sampled
within each ``cat_id`` x segment stratum. A sampled item is kept at every store, so the
warehouse coupling between stores (plan Section 2.4) is preserved.

The ``mode`` setting picks the size: ``smoke`` and ``sample`` draw a fixed number of
items per stratum, ``full`` keeps every item.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from rl_inventory.config import DataConfig, SampleConfig, SplitConfig
from rl_inventory.data import schema
from rl_inventory.data.prepare import list_stores, load_long

logger = logging.getLogger(__name__)

SEGMENTS = ("slow", "medium", "fast")
SEGMENT_DTYPE = pd.CategoricalDtype(list(SEGMENTS), ordered=True)
STRATUM_KEYS = ("cat_id", "segment")


class SampleError(ValueError):
    """Raised when velocities cannot be computed or segmented."""


def item_velocity(frame: pd.DataFrame, split: SplitConfig) -> pd.DataFrame:
    """Mean daily sales per item over the training window.

    Args:
        frame: Long table with ``store_id``, ``item_id``, ``cat_id``, ``dept_id``,
            ``date`` and ``sales``.
        split: Supplies the training window.

    Returns:
        One row per item with training rows: ``item_id``, ``cat_id``, ``dept_id``,
        ``total_sales``, ``store_days``, ``n_stores`` and ``velocity``.
    """
    in_train = (frame["date"] >= pd.Timestamp(split.train_start)) & (
        frame["date"] <= pd.Timestamp(split.train_end)
    )
    train = frame.loc[in_train]
    grouped = train.groupby(["item_id", "cat_id", "dept_id"], observed=True)
    out = grouped.agg(
        total_sales=("sales", "sum"),
        store_days=("sales", "size"),
        n_stores=("store_id", "nunique"),
    ).reset_index()
    return _finish_velocity(out)


def _finish_velocity(agg: pd.DataFrame) -> pd.DataFrame:
    agg = agg.astype({"total_sales": np.int64, "store_days": np.int64, "n_stores": np.int64})
    agg["velocity"] = agg["total_sales"] / agg["store_days"]
    ordered: pd.DataFrame = agg.sort_values("item_id", ignore_index=True)
    return ordered


def velocity_from_processed(processed_dir: Path, split: SplitConfig) -> pd.DataFrame:
    """Compute :func:`item_velocity` from the processed table, one store at a time."""
    cols = ["item_id", "cat_id", "dept_id", "date", "sales"]
    parts: list[pd.DataFrame] = []
    for store in list_stores(processed_dir):
        frame = load_long(processed_dir, stores=[store], columns=cols)
        part = item_velocity(frame.assign(store_id=store), split)
        parts.append(part[["item_id", "cat_id", "dept_id", "total_sales", "store_days"]])
    if not parts:
        msg = f"no store partitions under {processed_dir}; run `rl-inventory data prepare`"
        raise SampleError(msg)
    stacked = pd.concat(parts, ignore_index=True)
    for col in ("item_id", "cat_id", "dept_id"):
        stacked[col] = stacked[col].astype(str)
    agg = (
        stacked.groupby(["item_id", "cat_id", "dept_id"])
        .agg(
            total_sales=("total_sales", "sum"),
            store_days=("store_days", "sum"),
            n_stores=("store_days", "size"),
        )
        .reset_index()
    )
    return _finish_velocity(agg)


def segment_thresholds(
    velocity: pd.Series, configured: tuple[float, float] | None
) -> tuple[float, float]:
    """Velocity cut points ``(slow_max, medium_max)``.

    Uses ``configured`` when given, else the terciles of items with non-zero velocity.

    Raises:
        SampleError: If terciles are needed but no item has non-zero sales.
    """
    if configured is not None:
        return configured
    nonzero = velocity[velocity > 0]
    if nonzero.empty:
        msg = "no item has non-zero training sales; cannot compute velocity terciles"
        raise SampleError(msg)
    low, high = nonzero.quantile([1 / 3, 2 / 3]).to_numpy(dtype=float)
    return float(low), float(high)


def assign_segments(velocity: pd.Series, thresholds: tuple[float, float]) -> pd.Series:
    """Label each velocity ``slow`` (<= slow_max), ``medium`` (<= medium_max) or ``fast``."""
    low, high = thresholds
    labels = np.select([velocity <= low, velocity <= high], ["slow", "medium"], "fast")
    segments: pd.Series = pd.Series(
        labels, index=velocity.index, dtype=SEGMENT_DTYPE, name="segment"
    )
    return segments


def stratified_sample(
    items: pd.DataFrame, per_stratum: int | None, rng: np.random.Generator
) -> pd.DataFrame:
    """Draw up to ``per_stratum`` items from each ``cat_id`` x ``segment`` stratum.

    Strata and the items inside them are visited in sorted order, so the result
    depends only on the inputs and the generator state. ``per_stratum=None`` keeps
    every item.

    Returns:
        The sampled rows of ``items``, sorted by stratum then ``item_id``.
    """
    ordered: pd.DataFrame = items.sort_values([*STRATUM_KEYS, "item_id"], ignore_index=True)
    if per_stratum is None:
        return ordered
    picks: list[pd.DataFrame] = []
    for _, group in ordered.groupby(list(STRATUM_KEYS), observed=True, sort=True):
        take = min(per_stratum, len(group))
        chosen = rng.choice(len(group), size=take, replace=False)
        picks.append(group.iloc[np.sort(chosen)])
    if not picks:
        empty: pd.DataFrame = ordered.iloc[0:0]
        return empty
    return pd.concat(picks, ignore_index=True)


def build_sample(
    velocity: pd.DataFrame, sample: SampleConfig, n_stores: int | None = None
) -> tuple[pd.DataFrame, tuple[float, float]]:
    """Segment items by velocity and draw the stratified sample for ``sample.mode``.

    Args:
        velocity: Output of :func:`item_velocity` or :func:`velocity_from_processed`.
        sample: Mode, per-stratum counts, thresholds and seed.
        n_stores: Total number of stores; items stocked at fewer are logged.

    Returns:
        The sampled items with their ``segment``, and the thresholds used.
    """
    thresholds = segment_thresholds(velocity["velocity"], sample.velocity_thresholds)
    items = velocity.assign(segment=assign_segments(velocity["velocity"], thresholds))
    rng = np.random.default_rng(sample.seed)
    chosen = stratified_sample(items, sample.items_per_stratum, rng)
    if n_stores is not None:
        partial = chosen.loc[chosen["n_stores"] < n_stores, "item_id"]
        if len(partial):
            logger.warning(
                "%d sampled item(s) have training rows at fewer than %d stores, e.g. %s",
                len(partial),
                n_stores,
                ", ".join(map(str, partial.head(3))),
            )
    return chosen, thresholds


def strata_counts(chosen: pd.DataFrame) -> dict[str, int]:
    """Items per stratum as ``{"<cat_id>/<segment>": count}``."""
    counts = chosen.groupby(list(STRATUM_KEYS), observed=True).size()
    return {"/".join(map(str, key)): int(n) for key, n in zip(counts.index, counts, strict=True)}


def sample_dir(processed_dir: Path, mode: str) -> Path:
    """Directory holding the item list for one sample mode."""
    return processed_dir / schema.SAMPLES_DIR / mode


def run_sample(data: DataConfig) -> pd.DataFrame:
    """Compute velocities, draw the sample and write it under ``samples/<mode>/``.

    Writes ``items.parquet`` (one row per sampled item) and ``sample_summary.json``.
    Downstream steps load the long table for these items at every store with
    :func:`load_sample`.
    """
    processed = data.processed_dir
    velocity = velocity_from_processed(processed, data.split)
    n_stores = len(list_stores(processed))
    chosen, thresholds = build_sample(velocity, data.sample, n_stores)
    out_dir = sample_dir(processed, data.sample.mode)
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen.to_parquet(out_dir / schema.SAMPLE_ITEMS_FILE, index=False)
    summary = {
        "mode": data.sample.mode,
        "seed": data.sample.seed,
        "items_per_stratum": data.sample.items_per_stratum,
        "velocity_thresholds": list(thresholds),
        "thresholds_source": "config" if data.sample.velocity_thresholds else "terciles",
        "n_items": len(chosen),
        "n_stores": n_stores,
        "n_series": len(chosen) * n_stores,
        "strata": strata_counts(chosen),
    }
    (out_dir / schema.SAMPLE_SUMMARY_FILE).write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    logger.info(
        "sample mode=%s: %d items x %d stores = %d series; thresholds slow<=%.3f, "
        "medium<=%.3f units/day; strata %s",
        data.sample.mode,
        len(chosen),
        n_stores,
        len(chosen) * n_stores,
        thresholds[0],
        thresholds[1],
        summary["strata"],
    )
    return chosen


def load_sample(data: DataConfig, columns: list[str] | None = None) -> pd.DataFrame:
    """Long table rows for the sampled items of the active mode, at every store.

    Raises:
        SampleError: If ``rl-inventory data sample`` has not been run for this mode.
    """
    path = sample_dir(data.processed_dir, data.sample.mode) / schema.SAMPLE_ITEMS_FILE
    if not path.is_file():
        msg = f"{path} not found; run `rl-inventory data sample` first"
        raise SampleError(msg)
    items = pd.read_parquet(path, columns=["item_id"])["item_id"].astype(str).tolist()
    return load_long(data.processed_dir, items=items, columns=columns)
