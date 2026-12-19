"""Tests for rl_inventory.data.sample."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fixtures import m5_factory as f
from rl_inventory.config import Config, SampleConfig
from rl_inventory.data import schema
from rl_inventory.data.prepare import load_long
from rl_inventory.data.sample import (
    SampleError,
    assign_segments,
    build_sample,
    eligible_items,
    item_velocity,
    load_sample,
    on_sale_cutoff,
    run_sample,
    sample_dir,
    segment_thresholds,
    strata_counts,
    stratified_sample,
    velocity_from_processed,
)


def _expected_velocity(item: str) -> float:
    train_days = range(1, 91)
    values = [
        f.expected_sales(item, store, d)
        for store in f.STORES
        for d in train_days
        if f.week_index(d) >= f.intro_week(item, store)
    ]
    return float(np.mean(values))


@pytest.fixture
def velocity(prepared: Config) -> pd.DataFrame:
    return velocity_from_processed(prepared.data.processed_dir, prepared.data.split)


def _config(**changes: object) -> SampleConfig:
    base: dict[str, object] = {
        "mode": "sample",
        "n_items_per_stratum": 1,
        "smoke_items_per_stratum": 1,
        "seed": 3,
        "velocity_thresholds": None,
        "min_on_sale_days": 0,
    }
    return SampleConfig.model_validate({**base, **changes})


def test_velocity_is_mean_daily_training_sales(velocity: pd.DataFrame) -> None:
    by_item = velocity.set_index("item_id")
    for item in f.ITEMS:
        assert by_item.loc[item, "velocity"] == pytest.approx(_expected_velocity(item)), item
    assert (by_item["n_stores"] == 3).all()
    late_days = sum(90 - f.intro_week(f.LATE_ITEM, s) * 7 for s in f.STORES)
    assert by_item.loc[f.LATE_ITEM, "store_days"] == late_days


def test_velocity_per_store_matches_whole_frame(prepared: Config, velocity: pd.DataFrame) -> None:
    whole = item_velocity(load_long(prepared.data.processed_dir), prepared.data.split)
    assert whole["item_id"].astype(str).tolist() == velocity["item_id"].tolist()
    assert whole["velocity"].to_numpy() == pytest.approx(velocity["velocity"].to_numpy())
    assert (
        pd.to_datetime(whole["on_sale_from"]).tolist()
        == pd.to_datetime(velocity["on_sale_from"]).tolist()
    )


def test_on_sale_from_is_latest_first_day_across_stores(velocity: pd.DataFrame) -> None:
    by_item = velocity.set_index("item_id")["on_sale_from"].map(pd.Timestamp)
    late = max(f.intro_week(f.LATE_ITEM, s) for s in f.STORES)
    assert by_item[f.LATE_ITEM] == pd.Timestamp(f.FIRST_DATE + dt.timedelta(weeks=late))
    others = by_item.drop(f.LATE_ITEM)
    assert (others == pd.Timestamp(f.FIRST_DATE)).all()


def test_on_sale_cutoff_counts_the_last_training_days() -> None:
    assert on_sale_cutoff(dt.date(2015, 5, 23), 1) == dt.date(2015, 5, 23)
    assert on_sale_cutoff(dt.date(2015, 5, 23), 730) == dt.date(2013, 5, 24)


def _on_sale_items() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": ["A", "B", "C", "D"],
            "cat_id": ["FOODS"] * 4,
            "velocity": [1.0, 2.0, 3.0, 4.0],
            "n_stores": [10, 10, 7, 10],
            "on_sale_from": pd.to_datetime(
                ["2011-01-29", "2015-06-06", "2011-01-29", "2013-05-24"]
            ),
        }
    )


def test_eligible_items_need_every_store_since_the_cutoff() -> None:
    kept = eligible_items(_on_sale_items(), cutoff=dt.date(2013, 5, 24), n_stores=10)
    assert kept["item_id"].tolist() == ["A", "D"]
    no_store_check = eligible_items(_on_sale_items(), cutoff=dt.date(2013, 5, 24))
    assert no_store_check["item_id"].tolist() == ["A", "C", "D"]


def test_build_sample_drops_late_launches_but_keeps_catalogue_thresholds() -> None:
    items = _on_sale_items()
    cfg = _config(mode="full", min_on_sale_days=730)
    chosen, thresholds = build_sample(items, cfg, n_stores=10, train_end=dt.date(2015, 5, 23))
    assert chosen["item_id"].tolist() == ["A", "D"]
    assert thresholds == segment_thresholds(items["velocity"], None)


def test_build_sample_filter_is_off_without_train_end_or_days() -> None:
    items = _on_sale_items()
    unfiltered, _ = build_sample(items, _config(mode="full", min_on_sale_days=730))
    assert len(unfiltered) == len(items)
    off, _ = build_sample(items, _config(mode="full"), n_stores=10, train_end=dt.date(2015, 5, 23))
    assert len(off) == len(items)


def test_build_sample_with_no_eligible_item_fails() -> None:
    cfg = _config(mode="full", min_on_sale_days=10_000)
    with pytest.raises(SampleError, match="min_on_sale_days"):
        build_sample(_on_sale_items(), cfg, n_stores=10, train_end=dt.date(2015, 5, 23))


def test_run_sample_applies_the_on_sale_filter(prepared: Config) -> None:
    sample = prepared.data.sample.model_copy(update={"mode": "full", "min_on_sale_days": 60})
    data = prepared.data.model_copy(update={"sample": sample})
    chosen = run_sample(data)
    assert f.LATE_ITEM not in chosen["item_id"].tolist()
    assert (
        "on_sale_from"
        not in pd.read_parquet(
            sample_dir(data.processed_dir, "full") / schema.SAMPLE_ITEMS_FILE
        ).columns
    )
    summary = json.loads(
        (sample_dir(data.processed_dir, "full") / "sample_summary.json").read_text()
    )
    assert summary["min_on_sale_days"] == 60


def test_velocity_without_prepared_data(tmp_path: Path, prepared: Config) -> None:
    (tmp_path / schema.LONG_TABLE).mkdir()
    with pytest.raises(SampleError, match="no store partitions"):
        velocity_from_processed(tmp_path, prepared.data.split)


def test_terciles_of_nonzero_items() -> None:
    v = pd.Series([0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    low, high = segment_thresholds(v, None)
    nonzero = v[v > 0]
    assert low == pytest.approx(nonzero.quantile(1 / 3))
    assert high == pytest.approx(nonzero.quantile(2 / 3))


def test_configured_thresholds_win() -> None:
    assert segment_thresholds(pd.Series([1.0, 2.0]), (0.5, 1.5)) == (0.5, 1.5)


def test_thresholds_need_nonzero_items() -> None:
    with pytest.raises(SampleError, match="non-zero"):
        segment_thresholds(pd.Series([0.0, 0.0]), None)


def test_segment_boundaries_are_inclusive() -> None:
    seg = assign_segments(pd.Series([0.0, 1.0, 1.01, 2.0, 2.5]), (1.0, 2.0))
    assert seg.tolist() == ["slow", "slow", "medium", "medium", "fast"]
    assert list(seg.cat.categories) == ["slow", "medium", "fast"]


def test_fixture_segments(velocity: pd.DataFrame) -> None:
    chosen, _ = build_sample(velocity, _config(mode="full"))
    seg = dict(zip(chosen["item_id"], chosen["segment"].astype(str), strict=True))
    assert seg["FOODS_1_001"] == "fast"
    assert seg["FOODS_1_002"] == "slow"
    assert seg["HOBBIES_1_002"] == "slow"


def _items(n_per_stratum: int) -> pd.DataFrame:
    rows = [
        {"item_id": f"{cat}_{seg}_{i:02d}", "cat_id": cat, "segment": seg, "n_stores": 10}
        for cat in ("FOODS", "HOBBIES")
        for seg in ("slow", "medium", "fast")
        for i in range(n_per_stratum)
    ]
    frame = pd.DataFrame(rows, columns=["item_id", "cat_id", "segment", "n_stores"])
    frame["segment"] = frame["segment"].astype(pd.CategoricalDtype(["slow", "medium", "fast"]))
    return frame


def test_stratified_sample_is_reproducible() -> None:
    items = _items(10)
    a = stratified_sample(items, 3, np.random.default_rng(42))
    b = stratified_sample(items.sample(frac=1, random_state=1), 3, np.random.default_rng(42))
    pd.testing.assert_frame_equal(a, b)
    c = stratified_sample(items, 3, np.random.default_rng(43))
    assert a["item_id"].tolist() != c["item_id"].tolist()


def test_stratified_sample_counts_per_stratum() -> None:
    items = _items(4)
    chosen = stratified_sample(items, 3, np.random.default_rng(0))
    assert set(strata_counts(chosen).values()) == {3}
    assert len(strata_counts(chosen)) == 6
    capped = stratified_sample(items, 10, np.random.default_rng(0))
    assert len(capped) == len(items)


def test_full_mode_keeps_everything() -> None:
    items = _items(2)
    assert len(stratified_sample(items, None, np.random.default_rng(0))) == len(items)


def test_empty_items() -> None:
    out = stratified_sample(_items(0), 2, np.random.default_rng(0))
    assert out.empty


@pytest.mark.parametrize(("mode", "expected"), [("smoke", 2), ("sample", 5), ("full", None)])
def test_items_per_stratum_by_mode(mode: str, expected: int | None) -> None:
    cfg = _config(mode=mode, smoke_items_per_stratum=2, n_items_per_stratum=5)
    assert cfg.items_per_stratum == expected


def test_partial_store_coverage_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    v = pd.DataFrame(
        {
            "item_id": ["A", "B"],
            "cat_id": ["FOODS", "FOODS"],
            "velocity": [1.0, 2.0],
            "n_stores": [10, 7],
        }
    )
    build_sample(v, _config(mode="full"), n_stores=10)
    assert "1 sampled item(s) have training rows at fewer than 10 stores, e.g. B" in caplog.text


def test_run_sample_writes_items_and_keeps_all_stores(prepared: Config) -> None:
    data = prepared.data.model_copy(
        update={"sample": _config(mode="sample", n_items_per_stratum=1)}
    )
    chosen = run_sample(data)
    out = sample_dir(data.processed_dir, "sample")
    stored = pd.read_parquet(out / schema.SAMPLE_ITEMS_FILE)
    assert stored["item_id"].tolist() == chosen["item_id"].tolist()
    summary = json.loads((out / schema.SAMPLE_SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["n_items"] == len(chosen)
    assert summary["n_series"] == len(chosen) * 3
    assert summary["thresholds_source"] == "terciles"
    assert sum(summary["strata"].values()) == len(chosen)
    assert len(chosen) == len(strata_counts(chosen))  # one per non-empty stratum

    rows = load_sample(data)
    per_item = rows.groupby("item_id", observed=True)["store_id"].nunique()
    assert set(per_item.index.astype(str)) == set(chosen["item_id"])
    assert (per_item == 3).all()


def test_run_sample_is_reproducible(prepared: Config) -> None:
    data = prepared.data.model_copy(update={"sample": _config(n_items_per_stratum=1, seed=9)})
    first = run_sample(data)["item_id"].tolist()
    assert run_sample(data)["item_id"].tolist() == first


def test_load_sample_before_run(prepared: Config) -> None:
    with pytest.raises(SampleError, match="data sample"):
        load_sample(prepared.data)


def test_invalid_thresholds_rejected() -> None:
    with pytest.raises(ValueError, match="slow_max < medium_max"):
        _config(velocity_thresholds=[2.0, 1.0])
