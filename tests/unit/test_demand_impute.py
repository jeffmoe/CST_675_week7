"""Tests for de-censoring and its report (rl_inventory.demand.impute)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from fixtures.demand_factory import synthetic_demand
from rl_inventory.config import CensoringConfig, SplitConfig
from rl_inventory.demand.censoring import detect_stockouts
from rl_inventory.demand.impute import (
    SOURCE_ANY_STATE,
    SOURCE_LAMBDA,
    SOURCE_OBSERVED,
    SOURCE_SAME_STATE,
    ImputeError,
    decensor,
    decensor_report,
    impute_demand,
    sensitivity,
    training_level,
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


@pytest.fixture
def split() -> SplitConfig:
    return SplitConfig(
        train_start=dt.date(2020, 1, 1),
        train_end=dt.date(2020, 12, 31),
        holdout_start=dt.date(2021, 1, 1),
        holdout_end=dt.date(2021, 12, 31),
    )


N_DAYS = 40
RUN_DAY = 30


def store_series(store: str, state: str, rate: int, *, run: bool) -> pd.DataFrame:
    """Constant sales of ``rate``/day with a 3-day zero run at RUN_DAY if ``run``."""
    sales = np.full(N_DAYS, rate, dtype=np.int16)
    if run:
        sales[RUN_DAY : RUN_DAY + 3] = 0
    return pd.DataFrame(
        {
            "store_id": store,
            "item_id": "FOODS_1_001",
            "cat_id": "FOODS",
            "state_id": state,
            "date": pd.date_range("2020-01-01", periods=N_DAYS, freq="D"),
            "snap": np.int8(0),
            "sales": sales,
        }
    )


def build(*parts: pd.DataFrame) -> pd.DataFrame:
    frame = pd.concat(parts, ignore_index=True)
    for col in ("store_id", "item_id", "cat_id", "state_id"):
        frame[col] = frame[col].astype("category")
    return frame


def run_rows(out: pd.DataFrame, store: str) -> pd.DataFrame:
    rows = out[out["store_id"] == store]
    return rows.iloc[RUN_DAY : RUN_DAY + 3]


def test_same_state_store_is_preferred(censoring: CensoringConfig, split: SplitConfig) -> None:
    frame = build(
        store_series("CA_1", "CA", 2, run=True),
        store_series("CA_2", "CA", 4, run=False),
        store_series("TX_1", "TX", 9, run=False),
    )
    out = decensor(frame, censoring, split)
    run = run_rows(out, "CA_1")
    assert (run["impute_source"] == SOURCE_SAME_STATE).all()
    # level(CA_1) = 2 (flagged days excluded), CA_2 sells 4 at level 4 -> 2 * 4 / 4.
    assert np.allclose(run["demand_decensored"], 2.0)


def test_other_states_used_when_no_same_state_store(
    censoring: CensoringConfig, split: SplitConfig
) -> None:
    frame = build(
        store_series("CA_1", "CA", 3, run=True),
        store_series("CA_2", "CA", 4, run=True),
        store_series("TX_1", "TX", 6, run=False),
    )
    out = decensor(frame, censoring, split)
    run = run_rows(out, "CA_1")
    assert (run["impute_source"] == SOURCE_ANY_STATE).all()
    assert np.allclose(run["demand_decensored"], 3.0)


def test_single_store_item_falls_back_to_lambda(
    censoring: CensoringConfig, split: SplitConfig
) -> None:
    out = decensor(build(store_series("CA_1", "CA", 5, run=True)), censoring, split)
    run = run_rows(out, "CA_1")
    assert (run["impute_source"] == SOURCE_LAMBDA).all()
    assert np.allclose(run["demand_decensored"], run["lambda_used"])
    assert np.allclose(run["demand_decensored"], 5.0)


def test_sales_never_overwritten(censoring: CensoringConfig, split: SplitConfig) -> None:
    frame = synthetic_demand(seed=1)
    out = decensor(frame, censoring, split)
    assert (out["sales"].to_numpy() == frame["sales"].to_numpy()).all()
    observed = ~out["stockout_flag"].to_numpy()
    assert np.array_equal(
        out.loc[observed, "demand_decensored"].to_numpy(),
        out.loc[observed, "sales"].to_numpy(dtype=np.float32),
    )
    assert (out.loc[observed, "impute_source"] == SOURCE_OBSERVED).all()
    assert out["demand_decensored"].dtype == np.float32


def test_imputation_beats_leaving_zeros(censoring: CensoringConfig, split: SplitConfig) -> None:
    for seed in range(3):
        out = decensor(synthetic_demand(seed=seed), censoring, split)
        planted = out["planted"].to_numpy()
        truth = out["true_demand"].to_numpy(dtype=np.float64)[planted]
        imputed = out["demand_decensored"].to_numpy(dtype=np.float64)[planted]
        zeros = out["sales"].to_numpy(dtype=np.float64)[planted]
        assert np.abs(imputed - truth).mean() < np.abs(zeros - truth).mean()
        assert np.sqrt(((imputed - truth) ** 2).mean()) < np.sqrt(((zeros - truth) ** 2).mean())
        assert abs(imputed.sum() / truth.sum() - 1) < 0.15


def test_training_level_ignores_holdout_and_flagged_days(split: SplitConfig) -> None:
    frame = pd.DataFrame(
        {
            "store_id": "CA_1",
            "item_id": "X",
            "date": pd.to_datetime(["2020-12-30", "2020-12-31", "2021-01-01"]),
            "sales": [4, 0, 100],
            "stockout_flag": [False, True, False],
        }
    )
    level = training_level(frame, split)
    assert np.allclose(level, 4.0)


def test_missing_columns_rejected(split: SplitConfig) -> None:
    with pytest.raises(ImputeError, match="detect_stockouts"):
        impute_demand(pd.DataFrame({"store_id": ["a"]}), split)


def test_report_breakdowns(censoring: CensoringConfig, split: SplitConfig) -> None:
    out = decensor(synthetic_demand(seed=0), censoring, split)
    report = decensor_report(out, 0.01)
    totals = report["totals"]
    assert totals["days"] == len(out)
    assert totals["flagged_days"] == int(out["stockout_flag"].sum())
    assert totals["units_added"] > 0
    assert sum(totals["impute_sources"].values()) == len(out)
    stores = {row["store_id"] for row in report["by_store_id"]}
    assert stores == {"CA_1", "CA_2", "TX_1", "TX_2"}
    assert {row["cat_id"] for row in report["by_cat_id"]} == {"FOODS", "HOBBIES"}
    assert {row["snap"] for row in report["by_snap"]} == {0, 1}
    for rows in (report["by_store_id"], report["by_cat_id"], report["by_snap"]):
        assert sum(r["flagged_days"] for r in rows) == totals["flagged_days"]
        assert sum(r["days"] for r in rows) == totals["days"]
        assert all(0 <= r["share_flagged"] <= 1 for r in rows)


def test_sensitivity_is_monotone(censoring: CensoringConfig, split: SplitConfig) -> None:
    rows = sensitivity(synthetic_demand(seed=3), censoring, split, (0.005, 0.01, 0.05))
    assert [r["p_threshold"] for r in rows] == [0.005, 0.01, 0.05]
    shares = [r["share_flagged"] for r in rows]
    assert shares == sorted(shares)
    assert all("by_snap" in r for r in rows)


def test_flags_from_detect_are_used_as_is(censoring: CensoringConfig, split: SplitConfig) -> None:
    frame = synthetic_demand(seed=5)
    flagged = detect_stockouts(frame, censoring)
    a = impute_demand(flagged, split)
    b = decensor(frame, censoring, split)
    pd.testing.assert_frame_equal(a, b)
