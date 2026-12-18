"""Tests for Gate A: simulated vs held-out demand (rl_inventory.demand.gate_a)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from rl_inventory.config import GateAConfig, SplitConfig
from rl_inventory.demand.forecast import sample_demand
from rl_inventory.demand.gate_a import (
    GateAError,
    evaluate_gate_a,
    holdout_rows,
    ks_statistic,
    mape,
    snap_uplift,
)

START = pd.Timestamp("2021-01-01")
CATS = ("FOODS", "HOBBIES", "HOUSEHOLD")
SEGMENTS = ("slow", "medium", "fast")
RATES = {"slow": 0.4, "medium": 1.5, "fast": 6.0}
ALPHA = 0.3


@pytest.fixture
def gate() -> GateAConfig:
    return GateAConfig(
        n_paths=20,
        weekly_mape_max=0.15,
        ks_max=0.1,
        snap_uplift_abs_diff_max=0.05,
        snap_categories=("FOODS",),
    )


def holdout_frame(
    n_days: int = 182, items_per_stratum: int = 3, stores: int = 4, seed: int = 0
) -> pd.DataFrame:
    """Holdout rows whose actual demand is drawn from the model they carry."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(START, periods=n_days, freq="D")
    snap = np.asarray(dates.day <= 10)
    parts = []
    for cat in CATS:
        for seg in SEGMENTS:
            for _ in range(items_per_stratum * stores):
                weekday = np.array([0.9, 0.85, 0.85, 0.9, 1.05, 1.25, 1.2])[
                    np.asarray(dates.day_of_week)
                ]
                uplift = np.where(snap, 1.2, 1.0) if cat == "FOODS" else 1.0
                mean = RATES[seg] * rng.uniform(0.7, 1.3) * weekday * uplift
                parts.append(
                    pd.DataFrame(
                        {
                            "cat_id": cat,
                            "segment": seg,
                            "date": dates,
                            "snap": snap.astype(np.int8),
                            "forecast_mean": mean,
                            "dispersion": ALPHA,
                            "demand_decensored": sample_demand(mean, ALPHA, rng).astype(np.float32),
                        }
                    )
                )
    return pd.concat(parts, ignore_index=True)


def run(frame: pd.DataFrame, gate: GateAConfig, seed: int = 1) -> dict[str, object]:
    return evaluate_gate_a(frame, gate, START, np.random.default_rng(seed)).to_dict()


def test_gate_passes_when_the_model_is_right(gate: GateAConfig) -> None:
    result = run(holdout_frame(), gate)
    assert result["passed"] is True
    checks = result["checks"]
    assert isinstance(checks, dict)
    assert set(checks) == {"weekly_mape", "daily_ks", "snap_uplift"}
    for check in checks.values():
        assert check["evaluated"]
        assert check["passed"]
        assert check["value"] <= check["threshold"]
    assert checks["weekly_mape"]["n_weeks"] == 26
    assert set(checks["weekly_mape"]["by_cat_id"]) == set(CATS)
    assert set(checks["daily_ks"]["by_segment"]) == set(SEGMENTS)
    assert checks["snap_uplift"]["by_cat_id"]["FOODS"]["gated"] is True
    assert checks["snap_uplift"]["by_cat_id"]["HOBBIES"]["gated"] is False


def test_gate_fails_when_the_mean_is_biased(gate: GateAConfig) -> None:
    frame = holdout_frame()
    frame["forecast_mean"] *= 1.5
    result = run(frame, gate)
    assert result["passed"] is False
    assert result["checks"]["weekly_mape"]["passed"] is False  # type: ignore[index]


def test_gate_fails_when_the_spread_is_wrong(gate: GateAConfig) -> None:
    frame = holdout_frame()
    frame["dispersion"] = 5.0
    result = run(frame, gate)
    assert result["passed"] is False
    assert result["checks"]["daily_ks"]["passed"] is False  # type: ignore[index]


def test_gate_fails_when_snap_uplift_is_missed(gate: GateAConfig) -> None:
    frame = holdout_frame()
    foods_snap = (frame["cat_id"] == "FOODS") & (frame["snap"] == 1)
    frame.loc[foods_snap, "forecast_mean"] /= 1.2
    result = run(frame, gate)
    assert result["passed"] is False
    assert result["checks"]["snap_uplift"]["passed"] is False  # type: ignore[index]


def test_ungated_snap_category_cannot_fail_the_gate(gate: GateAConfig) -> None:
    frame = holdout_frame()
    frame = frame[frame["cat_id"] != "FOODS"].reset_index(drop=True)
    result = run(frame, gate)
    snap_check = result["checks"]["snap_uplift"]  # type: ignore[index]
    assert snap_check["evaluated"] is False
    assert result["passed"] is True


def test_holdout_shorter_than_a_week_fails(gate: GateAConfig) -> None:
    result = run(holdout_frame(n_days=5), gate)
    weekly = result["checks"]["weekly_mape"]  # type: ignore[index]
    assert weekly["evaluated"] is False
    assert weekly["n_weeks"] == 0
    assert result["passed"] is False


def test_gate_is_reproducible(gate: GateAConfig) -> None:
    frame = holdout_frame(n_days=28)
    assert run(frame, gate, seed=5) == run(frame, gate, seed=5)


def test_info_fields(gate: GateAConfig) -> None:
    result = run(holdout_frame(n_days=14), gate)
    assert result["n_paths"] == 20
    assert result["holdout_start"] == "2021-01-01"
    assert result["holdout_end"] == "2021-01-14"


def test_ks_statistic() -> None:
    assert ks_statistic([0, 1, 2, 3], [0, 1, 2, 3]) == 0.0
    assert ks_statistic([0, 0, 0], [5, 5]) == 1.0
    assert ks_statistic([0, 1], [1, 1]) == pytest.approx(0.5)
    assert np.isnan(ks_statistic([], [1, 2]))


def test_snap_uplift_and_mape() -> None:
    values = np.array([12.0, 12.0, 10.0, 10.0])
    snap = np.array([True, True, False, False])
    assert snap_uplift(values, snap) == pytest.approx(0.2)
    assert snap_uplift(values, np.zeros(4, dtype=bool)) is None
    assert snap_uplift(np.zeros(4), snap) is None
    assert mape(np.array([10.0, 0.0]), np.array([12.0, 3.0])) == pytest.approx(0.2)
    assert mape(np.array([0.0]), np.array([1.0])) is None


def test_holdout_rows_selects_the_window() -> None:
    frame = holdout_frame(n_days=10)
    split = SplitConfig(
        train_start=dt.date(2020, 1, 1),
        train_end=dt.date(2020, 12, 31),
        holdout_start=dt.date(2021, 1, 3),
        holdout_end=dt.date(2021, 1, 5),
    )
    rows = holdout_rows(frame, split)
    assert rows["date"].min() == pd.Timestamp("2021-01-03")
    assert rows["date"].max() == pd.Timestamp("2021-01-05")


def test_holdout_rows_errors() -> None:
    frame = holdout_frame(n_days=10)
    split = SplitConfig(
        train_start=dt.date(2019, 1, 1),
        train_end=dt.date(2019, 6, 1),
        holdout_start=dt.date(2019, 7, 1),
        holdout_end=dt.date(2019, 8, 1),
    )
    with pytest.raises(GateAError, match="no holdout rows"):
        holdout_rows(frame, split)
    with pytest.raises(GateAError, match="segment"):
        holdout_rows(frame.drop(columns="segment"), split)
