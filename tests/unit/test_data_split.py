"""Tests for rl_inventory.data.split and the split section of the config."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from fixtures import m5_factory as f
from rl_inventory.config import Config, SplitConfig, load_config
from rl_inventory.data.prepare import load_long
from rl_inventory.data.split import (
    SplitError,
    assert_no_overlap,
    day_number_for,
    split_day_ranges,
    split_train_holdout,
)


def test_base_split_is_final_365_days(base_config_path: Path) -> None:
    split = load_config(base_path=base_config_path).data.split
    train, holdout = split_day_ranges(split)
    assert (train.start, train.stop - 1) == (1, 1576)
    assert (holdout.start, holdout.stop - 1) == (1577, 1941)
    assert split.holdout_days == 365
    assert split.train_days == 1576
    assert split.holdout_start == split.train_end + dt.timedelta(days=1)


def test_smoke_split_is_28_days(repo_root: Path, base_config_path: Path) -> None:
    cfg = load_config(repo_root / "configs" / "smoke.yaml", base_path=base_config_path)
    _, holdout = split_day_ranges(cfg.data.split)
    assert (holdout.start, holdout.stop - 1) == (1941 - 27, 1941)
    assert cfg.data.holdout_days == 28


def test_day_number_for() -> None:
    assert day_number_for(dt.date(2011, 1, 29)) == 1
    assert day_number_for(dt.date(2016, 5, 22)) == 1941


def _split(**changes: Any) -> dict[str, Any]:
    base = {
        "train_start": "2011-01-29",
        "train_end": "2015-05-23",
        "holdout_start": "2015-05-24",
        "holdout_end": "2016-05-22",
    }
    return {**base, **changes}


@pytest.mark.parametrize(
    "changes",
    [
        {"holdout_start": "2015-05-23"},  # shares a day with train
        {"train_end": "2015-06-01"},  # train runs into the holdout
        {"train_start": "2015-06-01"},  # train starts after it ends
        {"holdout_end": "2015-01-01"},  # holdout ends before it starts
    ],
)
def test_overlapping_or_reversed_split_rejected(changes: dict[str, str]) -> None:
    with pytest.raises(ValidationError):
        SplitConfig.model_validate(_split(**changes))


def test_split_dates_parse_from_yaml() -> None:
    data = yaml.safe_load(
        "train_start: 2011-01-29\ntrain_end: 2011-02-01\n"
        "holdout_start: 2011-02-02\nholdout_end: 2011-02-03\n"
    )
    split = SplitConfig.model_validate(data)
    assert split.holdout_days == 2


def test_split_fixture_boundaries(prepared: Config) -> None:
    frame = load_long(prepared.data.processed_dir)
    train, holdout = split_train_holdout(frame, prepared.data.split)
    assert train["date"].max() == pd.Timestamp(f.TRAIN_END)
    assert holdout["date"].min() == pd.Timestamp(f.HOLDOUT_START)
    assert holdout["date"].max() == pd.Timestamp(f.HOLDOUT_END)
    assert train["d"].max() == 90
    assert holdout["d"].min() == 91
    assert len(train) + len(holdout) == len(frame)
    assert set(train["date"]).isdisjoint(set(holdout["date"]))


def test_rows_outside_both_windows_are_dropped(prepared: Config) -> None:
    frame = load_long(prepared.data.processed_dir)
    split = prepared.data.split.model_copy(update={"holdout_end": f.date_of(100)})
    train, holdout = split_train_holdout(frame, split)
    assert holdout["d"].max() == 100
    assert len(train) + len(holdout) < len(frame)


def test_empty_window_rejected(prepared: Config) -> None:
    frame = load_long(prepared.data.processed_dir)
    late = dt.date(2020, 1, 1)
    split = prepared.data.split.model_copy(
        update={"holdout_start": late, "holdout_end": late + dt.timedelta(days=5)}
    )
    with pytest.raises(SplitError, match="holdout window has no rows"):
        split_train_holdout(frame, split)


def test_assert_no_overlap_detects_shared_dates() -> None:
    a = pd.DataFrame({"date": pd.to_datetime(["2011-01-29", "2011-01-30"])})
    b = pd.DataFrame({"date": pd.to_datetime(["2011-01-30", "2011-01-31"])})
    with pytest.raises(SplitError, match="share 1 date"):
        assert_no_overlap(a, b)
    assert_no_overlap(a.iloc[:1], b)
