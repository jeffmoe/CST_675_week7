"""Tests for stockout detection on zero-sales runs (rl_inventory.demand.censoring)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from fixtures.demand_factory import precision_recall, synthetic_demand
from rl_inventory.config import CensoringConfig
from rl_inventory.demand.censoring import (
    CENSORING_COLUMNS,
    NO_RUN,
    CensoringError,
    detect_stockouts,
    with_threshold,
)


@pytest.fixture
def censoring() -> CensoringConfig:
    return CensoringConfig(
        p_threshold=0.01,
        sensitivity_thresholds=(0.005, 0.01, 0.05),
        lookback_days=28,
        min_history_days=7,
        min_rate=0.1,
    )


def series(values: list[int], store: str = "CA_1", item: str = "FOODS_1_001") -> pd.DataFrame:
    return pd.DataFrame(
        {
            "store_id": store,
            "item_id": item,
            "date": pd.date_range("2020-01-01", periods=len(values), freq="D"),
            "sales": np.asarray(values, dtype=np.int16),
        }
    )


def test_detection_precision_and_recall_on_synthetic(censoring: CensoringConfig) -> None:
    for seed in range(3):
        frame = synthetic_demand(seed=seed)
        out = detect_stockouts(frame, censoring)
        precision, recall = precision_recall(
            out["stockout_flag"].to_numpy(), out["planted"].to_numpy()
        )
        assert precision > 0.8, (seed, precision)
        assert recall > 0.8, (seed, recall)


def test_run_columns_on_a_known_run(censoring: CensoringConfig) -> None:
    out = detect_stockouts(series([5] * 28 + [0, 0, 0] + [5] * 10), censoring)
    assert set(CENSORING_COLUMNS) <= set(out.columns)
    run = out.iloc[28:31]
    assert run["stockout_flag"].all()
    assert (run["run_length"] == 3).all()
    assert run["run_id"].nunique() == 1
    assert run["run_id"].iloc[0] != NO_RUN
    assert np.allclose(run["lambda_used"], 5.0)
    rest = out.drop(index=run.index)
    assert not rest["stockout_flag"].any()
    assert (rest["run_id"] == NO_RUN).all()
    assert (rest["run_length"] == 0).all()
    assert rest["lambda_used"].isna().all()
    assert out["run_id"].dtype == np.int32
    assert out["lambda_used"].dtype == np.float32


def test_unlikely_only_runs_are_flagged(censoring: CensoringConfig) -> None:
    # lambda = 1, r = 2: exp(-2) = 0.135 is not unlikely.
    out = detect_stockouts(series([1] * 28 + [0, 0] + [1] * 5), censoring)
    assert not out["stockout_flag"].any()


@pytest.mark.parametrize(("threshold", "flagged"), [(0.01, False), (0.05, True)])
def test_threshold_boundary(censoring: CensoringConfig, threshold: float, flagged: bool) -> None:
    # lambda = 2, r = 2: exp(-4) = 0.0183, between the two thresholds.
    out = detect_stockouts(
        series([2] * 28 + [0, 0] + [2] * 5), with_threshold(censoring, threshold)
    )
    assert bool(out["stockout_flag"].any()) is flagged
    assert math.exp(-4) == pytest.approx(0.0183, abs=1e-4)


def test_lookback_uses_only_the_previous_window(censoring: CensoringConfig) -> None:
    # 100 slow days, then 28 days at 10/day: lambda must be 10, not the long-run mean.
    values = [0, 1] * 50 + [10] * 28 + [0, 0] + [10] * 3
    out = detect_stockouts(series(values), censoring)
    run = out.iloc[128:130]
    assert np.allclose(run["lambda_used"], 10.0)
    assert run["stockout_flag"].all()


def test_low_rate_items_are_intermittent_and_never_flagged(censoring: CensoringConfig) -> None:
    values = ([1] + [0] * 27) * 2 + [0] * 60
    out = detect_stockouts(series(values), censoring)
    assert not out["stockout_flag"].any()
    long_run = out.iloc[57:]
    assert long_run["intermittent"].all()
    assert (long_run["lambda_used"] < censoring.min_rate).all()


def test_all_zero_series(censoring: CensoringConfig) -> None:
    out = detect_stockouts(series([0] * 60), censoring)
    assert not out["stockout_flag"].any()
    assert out["intermittent"].all()
    assert (out["lambda_used"] == 0).all()
    assert (out["run_length"] == 60).all()


def test_run_at_the_very_start_uses_the_days_after(censoring: CensoringConfig) -> None:
    out = detect_stockouts(series([0] * 5 + [6] * 40), censoring)
    start = out.iloc[:5]
    assert start["stockout_flag"].all()
    assert np.allclose(start["lambda_used"], 6.0)


def test_short_history_on_both_sides_uses_both(censoring: CensoringConfig) -> None:
    out = detect_stockouts(series([4, 4, 4, 0, 0, 0, 0, 2, 2]), censoring)
    run = out.iloc[3:7]
    assert np.allclose(run["lambda_used"], 16 / 5)
    assert run["stockout_flag"].all()


def test_runs_do_not_cross_series(censoring: CensoringConfig) -> None:
    a = series([5] * 30 + [0], store="CA_1")
    b = series([0] + [5] * 30, store="CA_2")
    out = detect_stockouts(pd.concat([a, b], ignore_index=True), censoring)
    last_a = out[(out["store_id"] == "CA_1")].iloc[-1]
    first_b = out[(out["store_id"] == "CA_2")].iloc[0]
    assert last_a["run_id"] != first_b["run_id"]
    assert last_a["run_length"] == first_b["run_length"] == 1


def test_input_order_does_not_matter(censoring: CensoringConfig) -> None:
    frame = synthetic_demand(seed=4)
    shuffled = frame.sample(frac=1.0, random_state=1)
    a = detect_stockouts(frame, censoring)
    b = detect_stockouts(shuffled, censoring)
    pd.testing.assert_frame_equal(a, b)


def test_single_store_and_no_zero_rows(censoring: CensoringConfig) -> None:
    out = detect_stockouts(series([3] * 10), censoring)
    assert not out["stockout_flag"].any()
    assert (out["run_id"] == NO_RUN).all()


def test_sales_column_unchanged(censoring: CensoringConfig) -> None:
    frame = synthetic_demand(seed=2)
    out = detect_stockouts(frame, censoring)
    assert (out["sales"].to_numpy() == frame["sales"].to_numpy()).all()


def test_missing_columns_rejected(censoring: CensoringConfig) -> None:
    with pytest.raises(CensoringError, match="sales"):
        detect_stockouts(series([1, 2]).drop(columns="sales"), censoring)


@pytest.mark.parametrize("bad", [-1.0, np.nan])
def test_bad_sales_rejected(censoring: CensoringConfig, bad: float) -> None:
    frame = series([1, 2, 3]).astype({"sales": np.float64})
    frame.loc[1, "sales"] = bad
    with pytest.raises(CensoringError, match="non-negative"):
        detect_stockouts(frame, censoring)


def test_with_threshold_copies(censoring: CensoringConfig) -> None:
    other = with_threshold(censoring, 0.05)
    assert other.p_threshold == 0.05
    assert censoring.p_threshold == 0.01
    assert other.lookback_days == censoring.lookback_days
