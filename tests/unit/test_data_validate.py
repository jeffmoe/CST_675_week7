"""Tests for rl_inventory.data.validate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from rl_inventory.config import Config
from rl_inventory.data import schema
from rl_inventory.data.prepare import PrepareError, load_long
from rl_inventory.data.validate import (
    DataValidationError,
    validate_frame,
    validate_processed,
)


@pytest.fixture
def frame(prepared: Config) -> pd.DataFrame:
    return load_long(prepared.data.processed_dir, stores=["CA_1"])


def _failures(frame: pd.DataFrame) -> tuple[str, ...]:
    with pytest.raises(DataValidationError) as exc:
        validate_frame(frame)
    return exc.value.failures


def test_valid_frame_passes(frame: pd.DataFrame) -> None:
    report = validate_frame(frame)
    assert report.rows == len(frame)
    assert report.series == 6
    assert report.stores == 1


def test_negative_sales(frame: pd.DataFrame) -> None:
    frame.loc[frame.index[5], "sales"] = -1
    (failure,) = _failures(frame)
    assert "1 row(s) with negative sales" in failure
    assert "sales=-1" in failure


def test_non_contiguous_dates(frame: pd.DataFrame) -> None:
    gappy = frame.drop(index=frame.index[10])
    (failure,) = _failures(gappy)
    assert "1 series with non-contiguous dates" in failure
    assert "CA_1/FOODS_1_001" in failure


def test_duplicate_rows(frame: pd.DataFrame) -> None:
    doubled = pd.concat([frame, frame.iloc[[3]]], ignore_index=True)
    (failure,) = _failures(doubled)
    assert "2 row(s) share a (store_id, item_id, date)" in failure


@pytest.mark.parametrize("price", [0.0, -1.5])
def test_non_positive_price(frame: pd.DataFrame, price: float) -> None:
    frame.loc[frame.index[0], "sell_price"] = np.float32(price)
    (failure,) = _failures(frame)
    assert "non-positive price" in failure


def test_snap_outside_0_1(frame: pd.DataFrame) -> None:
    frame.loc[frame.index[:2], "snap"] = np.int8(2)
    (failure,) = _failures(frame)
    assert "2 row(s) with snap not in {0, 1}: [2]" in failure


def test_missing_column_and_wrong_dtype(frame: pd.DataFrame) -> None:
    broken = frame.drop(columns=["price_change_vs_4wk"]).astype({"sales": float})
    failures = _failures(broken)
    assert "missing column 'price_change_vs_4wk'" in failures
    assert any("'sales' should be integer, got float64" in f for f in failures)


def test_nulls_in_required_columns(frame: pd.DataFrame) -> None:
    frame.loc[frame.index[:3], "sell_price"] = np.nan
    (failure,) = _failures(frame)
    assert failure == "column 'sell_price' has 3 null value(s)"


def test_every_failure_is_listed(frame: pd.DataFrame) -> None:
    frame.loc[frame.index[0], "sales"] = -2
    frame.loc[frame.index[1], "sell_price"] = np.float32(0)
    frame.loc[frame.index[2], "snap"] = np.int8(3)
    broken = pd.concat([frame, frame.iloc[[4]]], ignore_index=True).drop(index=50)
    with pytest.raises(DataValidationError) as exc:
        validate_frame(broken)
    assert len(exc.value.failures) == 5
    assert str(exc.value).startswith("5 data validation failure(s):")


def test_validate_processed_ok(prepared: Config, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level("INFO", logger="rl_inventory.data.validate"):
        report = validate_processed(prepared.data.processed_dir)
    assert report.stores == 3
    assert report.series == 18
    assert report.rows == len(load_long(prepared.data.processed_dir))
    assert f"validated {report.rows} rows, 18 series across 3 stores" in caplog.text


def test_validate_processed_prefixes_store(prepared: Config) -> None:
    processed = prepared.data.processed_dir
    path = schema.partition_dir(processed, "TX_1") / schema.PART_FILE
    part = pd.read_parquet(path)
    part.loc[part.index[0], "sales"] = np.int16(-5)
    part.to_parquet(path, index=False)
    with pytest.raises(DataValidationError) as exc:
        validate_processed(processed)
    assert len(exc.value.failures) == 1
    assert exc.value.failures[0].startswith("[TX_1] 1 row(s) with negative sales")


def test_validate_processed_without_table(tmp_path: Path) -> None:
    with pytest.raises(PrepareError):
        validate_processed(tmp_path)


def test_validate_processed_empty_table(tmp_path: Path) -> None:
    schema.long_table_dir(tmp_path).mkdir(parents=True)
    with pytest.raises(DataValidationError, match="no store partitions"):
        validate_processed(tmp_path)
