"""Tests for rl_inventory.data.prepare against the M5-shaped fixture."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fixtures import m5_factory as f
from rl_inventory.config import Config
from rl_inventory.data import schema
from rl_inventory.data.prepare import (
    PrepareError,
    add_price_change,
    add_supplier,
    apply_dtypes,
    calendar_for_state,
    join_calendar,
    join_prices,
    list_stores,
    load_long,
    melt_sales,
    prepare,
    publish_partitions,
    read_calendar,
    read_prices,
    read_sales,
    replace_file,
)


@pytest.fixture
def raw_tables(raw_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    calendar = read_calendar(raw_dir / schema.CALENDAR_FILE)
    sales = read_sales(raw_dir / schema.SALES_FILE)
    prices = add_price_change(read_prices(raw_dir / schema.PRICES_FILE), 4)
    return calendar, sales, prices


@pytest.fixture
def long_table(prepared: Config) -> pd.DataFrame:
    return load_long(prepared.data.processed_dir)


def _row(frame: pd.DataFrame, store: str, item: str, d: int) -> pd.Series:
    match = frame[(frame.store_id == store) & (frame.item_id == item) & (frame.d == d)]
    assert len(match) == 1
    return match.iloc[0]


# --- reading ------------------------------------------------------------------------


def test_read_calendar_types(raw_dir: Path) -> None:
    cal = read_calendar(raw_dir / schema.CALENDAR_FILE)
    assert cal["d"].dtype == np.int16
    assert cal["d"].tolist() == list(range(1, f.N_DAYS + 1))
    assert pd.api.types.is_datetime64_any_dtype(cal["date"])
    assert isinstance(cal["event_name_1"].dtype, pd.CategoricalDtype)
    assert cal["snap_CA"].dtype == np.int8


def test_read_sales_types(raw_dir: Path) -> None:
    sales = read_sales(raw_dir / schema.SALES_FILE)
    assert len(sales) == len(f.STORES) * len(f.ITEMS)
    assert sales["d_1"].dtype == np.int16
    assert isinstance(sales["store_id"].dtype, pd.CategoricalDtype)


# --- melt ---------------------------------------------------------------------------


def test_melt_shape_order_and_values(m5: f.M5Fixture) -> None:
    long = melt_sales(m5.sales)
    assert len(long) == len(m5.sales) * f.N_DAYS
    assert list(long.columns) == [*schema.SALES_ID_COLUMNS, "d", "sales"]
    assert long["d"].dtype == np.int16
    assert long["sales"].dtype == np.int16
    first = long.iloc[: f.N_DAYS]
    assert first["d"].tolist() == list(range(1, f.N_DAYS + 1))
    assert first["store_id"].unique().tolist() == ["CA_1"]
    for store in f.STORES:
        for item in f.ITEMS:
            series = long[(long.store_id == store) & (long.item_id == item)]
            expected = [f.expected_sales(item, store, d) for d in range(1, f.N_DAYS + 1)]
            assert series["sales"].tolist() == expected


def test_melt_matches_pandas_melt(m5: f.M5Fixture) -> None:
    ours = melt_sales(m5.sales)
    ids = list(schema.SALES_ID_COLUMNS)
    ref = m5.sales.melt(id_vars=ids, value_vars=[c for c in m5.sales if c.startswith("d_")])
    ref["d"] = ref["variable"].str.removeprefix("d_").astype(int)
    ref = ref.sort_values(["store_id", "item_id", "d"], ignore_index=True)
    ours = ours.sort_values(["store_id", "item_id", "d"], ignore_index=True)
    assert ours["sales"].tolist() == ref["value"].tolist()
    assert ours["d"].tolist() == ref["d"].tolist()


def test_melt_planted_zero_run(m5: f.M5Fixture) -> None:
    long = melt_sales(m5.sales)
    run = long[
        (long.store_id == f.STOCKOUT_STORE)
        & (long.item_id == f.STOCKOUT_ITEM)
        & long.d.isin(f.STOCKOUT_DAYS)
    ]
    assert len(run) == len(f.STOCKOUT_DAYS)
    assert (run["sales"] == 0).all()


def test_melt_without_day_columns_fails() -> None:
    with pytest.raises(PrepareError, match="no d_<n>"):
        melt_sales(pd.DataFrame({"item_id": ["a"]}))


# --- calendar and SNAP --------------------------------------------------------------


@pytest.mark.parametrize("state", ["CA", "TX", "WI"])
def test_calendar_for_state_picks_that_states_snap(raw_dir: Path, state: str) -> None:
    cal = read_calendar(raw_dir / schema.CALENDAR_FILE)
    out = calendar_for_state(cal, state)
    assert "snap" in out.columns
    assert not any(c.startswith("snap_") for c in out.columns)
    assert out["snap"].tolist() == cal[f"snap_{state}"].tolist()


def test_calendar_for_unknown_state_fails(raw_dir: Path) -> None:
    cal = read_calendar(raw_dir / schema.CALENDAR_FILE)
    with pytest.raises(PrepareError, match="snap_NY"):
        calendar_for_state(cal, "NY")


def test_snap_column_follows_store_state(long_table: pd.DataFrame) -> None:
    for store, state in f.STORES.items():
        rows = long_table[long_table.store_id == store]
        expected = rows["date"].dt.day.isin(f.SNAP_DAYS[state]).astype(int)
        assert rows["snap"].tolist() == expected.tolist(), store
    # CA and TX differ on, e.g., the 1st and the 15th of the month.
    ca = _row(long_table, "CA_1", "FOODS_1_001", 4)  # 2011-02-01
    tx = _row(long_table, "TX_1", "FOODS_1_001", 4)
    assert (ca["snap"], tx["snap"]) == (1, 0)


def test_join_calendar_rejects_mixed_states(raw_tables: tuple[pd.DataFrame, ...]) -> None:
    calendar, sales, _ = raw_tables
    with pytest.raises(PrepareError, match="one state"):
        join_calendar(melt_sales(sales), calendar)


def test_join_calendar_rejects_unknown_days(raw_tables: tuple[pd.DataFrame, ...]) -> None:
    calendar, sales, _ = raw_tables
    long = melt_sales(sales[sales.store_id == "CA_1"])
    with pytest.raises(PrepareError, match="missing from the calendar"):
        join_calendar(long, calendar[calendar.d <= 100])


def test_calendar_columns_joined(long_table: pd.DataFrame) -> None:
    row = _row(long_table, "CA_2", "FOODS_2_001", 20)
    assert row["event_name_1"] == "ValentinesDay"
    assert row["event_type_1"] == "Cultural"
    assert row["event_name_2"] == "Purim"
    assert row["event_type_2"] == "Religious"
    assert row["date"] == pd.Timestamp(f.date_of(20))
    assert row["weekday"] == f.date_of(20).strftime("%A")
    assert (row["month"], row["year"]) == (2, 2011)
    assert row["wm_yr_wk"] == f.FIRST_WEEK + f.week_index(20)
    assert pd.isna(_row(long_table, "CA_2", "FOODS_2_001", 21)["event_name_1"])


# --- prices -------------------------------------------------------------------------


def test_not_yet_on_sale_rows_are_dropped(long_table: pd.DataFrame) -> None:
    for store in f.STORES:
        late = long_table[(long_table.store_id == store) & (long_table.item_id == f.LATE_ITEM)]
        first_day = f.intro_week(f.LATE_ITEM, store) * 7 + 1
        assert late["d"].min() == first_day
        assert len(late) == f.N_DAYS - first_day + 1
    assert long_table["sell_price"].notna().all()
    assert len(long_table) == f.expected_rows()


def test_join_prices_counts_dropped_rows(raw_tables: tuple[pd.DataFrame, ...]) -> None:
    calendar, sales, prices = raw_tables
    long = join_calendar(melt_sales(sales[sales.store_id == "TX_1"]), calendar)
    _, dropped, gaps = join_prices(long, prices[prices.store_id == "TX_1"])
    assert dropped == f.LATE_INTRO_WEEK_TX * 7
    assert gaps == 0


def test_price_gap_after_first_sale_is_forward_filled(
    raw_tables: tuple[pd.DataFrame, ...], caplog: pytest.LogCaptureFixture
) -> None:
    calendar, sales, prices = raw_tables
    store_prices = prices[prices.store_id == "CA_1"]
    gap_week = f.FIRST_WEEK + 3
    holed = store_prices[
        ~((store_prices.item_id == "FOODS_2_001") & (store_prices.wm_yr_wk == gap_week))
    ]
    long = join_calendar(melt_sales(sales[sales.store_id == "CA_1"]), calendar)
    joined, dropped, gaps = join_prices(long, holed)
    assert gaps == 7
    assert dropped == f.LATE_INTRO_WEEK * 7
    filled = joined[(joined.item_id == "FOODS_2_001") & (joined.wm_yr_wk == gap_week)]
    assert (filled["sell_price"] == np.float32(3.5)).all()
    assert (filled["price_change_vs_4wk"] == 0).all()
    assert "forward-filled 7" in caplog.text


def test_price_join_values(long_table: pd.DataFrame) -> None:
    row = _row(long_table, "TX_1", "HOBBIES_1_001", 50)
    assert row["sell_price"] == np.float32(9.99)
    assert long_table["sell_price"].dtype == np.float32


def test_price_change_vs_4wk_known_values(long_table: pd.DataFrame) -> None:
    def change(week: int) -> float:
        return float(_row(long_table, "CA_1", f.PROMO_ITEM, week * 7 + 1)["price_change_vs_4wk"])

    base, promo = f.PROMO_BASE_PRICE, f.PROMO_PRICE
    assert change(0) == pytest.approx(0.0)
    assert change(f.PROMO_WEEK - 1) == pytest.approx(0.0)
    assert change(f.PROMO_WEEK) == pytest.approx(promo / ((3 * base + promo) / 4) - 1)
    assert change(f.PROMO_WEEK + 1) == pytest.approx(promo / ((2 * base + 2 * promo) / 4) - 1)
    assert change(f.PROMO_WEEK + 3) == pytest.approx(0.0)
    assert long_table["price_change_vs_4wk"].dtype == np.float32


def test_price_change_uses_available_weeks_after_launch() -> None:
    prices = pd.DataFrame(
        {
            "store_id": ["S"] * 3,
            "item_id": ["I"] * 3,
            "wm_yr_wk": [3, 1, 2],
            "sell_price": [4.0, 1.0, 2.0],
        }
    )
    out = add_price_change(prices, 4)
    assert out["wm_yr_wk"].tolist() == [1, 2, 3]
    expected = [0.0, 2 / 1.5 - 1, 4 / (7 / 3) - 1]
    assert out["price_change_vs_4wk"].tolist() == pytest.approx(expected)


def test_price_change_window_is_configurable() -> None:
    prices = pd.DataFrame(
        {
            "store_id": ["S"] * 3,
            "item_id": ["I"] * 3,
            "wm_yr_wk": [1, 2, 3],
            "sell_price": [1.0, 2.0, 4.0],
        }
    )
    out = add_price_change(prices, 2)
    assert out["price_change_vs_4wk"].tolist() == pytest.approx([0.0, 2 / 1.5 - 1, 4 / 3 - 1])


# --- supplier and output ------------------------------------------------------------


def test_supplier_is_department(long_table: pd.DataFrame) -> None:
    assert (long_table["supplier_id"].astype(str) == long_table["dept_id"].astype(str)).all()
    assert long_table["supplier_id"].nunique() == 3


def test_supplier_level_can_be_category() -> None:
    frame = pd.DataFrame({"dept_id": ["FOODS_1"], "cat_id": ["FOODS"]})
    assert add_supplier(frame, "cat_id")["supplier_id"].tolist() == ["FOODS"]


def test_apply_dtypes_sets_shared_categories() -> None:
    dtype = pd.CategoricalDtype(["a", "b", "c"])
    frame = pd.DataFrame({"x": pd.Categorical(["b"]), "y": ["a"]})
    out = apply_dtypes(frame, {"x": dtype, "y": dtype, "z": dtype})
    assert out["x"].dtype == dtype
    assert out["y"].dtype == dtype


def test_long_table_schema(long_table: pd.DataFrame) -> None:
    assert list(long_table.columns) == list(schema.LONG_COLUMNS)
    for col in ("store_id", "item_id", "dept_id", "cat_id", "state_id", "supplier_id"):
        assert isinstance(long_table[col].dtype, pd.CategoricalDtype), col
    assert long_table["d"].dtype == np.int16
    assert long_table["sales"].dtype == np.int16
    assert long_table["snap"].dtype == np.int8
    assert long_table["wm_yr_wk"].dtype == np.int16


def test_prepare_writes_partitions_and_summary(prepared: Config) -> None:
    processed = prepared.data.processed_dir
    assert list_stores(processed) == sorted(f.STORES)
    for store in f.STORES:
        assert (schema.partition_dir(processed, store) / schema.PART_FILE).is_file()
    summary = json.loads((processed / schema.SUMMARY_FILE).read_text(encoding="utf-8"))
    assert summary["total_rows"] == f.expected_rows()
    assert summary["not_on_sale_dropped"] == f.expected_dropped()
    assert summary["supplier_level"] == "dept_id"
    assert summary["n_suppliers"] == 3
    assert not schema.long_table_dir(processed).with_name("m5_long.tmp").exists()


def test_prepare_is_repeatable(prepared: Config, caplog: pytest.LogCaptureFixture) -> None:
    data = prepared.data
    first = load_long(data.processed_dir)
    with caplog.at_level("INFO", logger="rl_inventory.data.prepare"):
        summary = prepare(data.raw_dir, data.processed_dir, "dept_id", 4)
    second = load_long(data.processed_dir)
    pd.testing.assert_frame_equal(first, second)
    assert summary.total_rows == f.expected_rows()
    assert f"prepared {f.expected_rows()} rows for 3 stores" in caplog.text
    assert "assumption: supplier_id = dept_id" in caplog.text


def test_prepare_missing_raw_files(tmp_path: Path) -> None:
    with pytest.raises(PrepareError, match="data download"):
        prepare(tmp_path, tmp_path / "out", "dept_id", 4)


def test_load_long_filters(prepared: Config) -> None:
    processed = prepared.data.processed_dir
    part = load_long(processed, stores=["TX_1"], items=["FOODS_1_001"], columns=["d", "sales"])
    assert list(part.columns) == ["d", "sales"]
    assert len(part) == f.N_DAYS


def test_load_long_before_prepare(tmp_path: Path) -> None:
    with pytest.raises(PrepareError, match="data prepare"):
        load_long(tmp_path)


def test_publish_removes_stale_partitions(tmp_path: Path) -> None:
    final, staging = tmp_path / "final", tmp_path / "staging"
    (final / "store_id=OLD").mkdir(parents=True)
    (final / "stray.txt").write_text("x", encoding="utf-8")
    (staging / "store_id=NEW").mkdir(parents=True)
    (staging / "store_id=NEW" / schema.PART_FILE).write_bytes(b"new")
    publish_partitions(staging, final)
    assert sorted(p.name for p in final.iterdir()) == ["store_id=NEW"]
    assert (final / "store_id=NEW" / schema.PART_FILE).read_bytes() == b"new"
    assert not staging.exists()


def test_replace_file_retries_when_locked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    src, dst = tmp_path / "a", tmp_path / "b"
    src.write_bytes(b"data")
    real_replace = os.replace
    calls: list[int] = []

    def flaky(a: Path, b: Path) -> None:
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError("locked")
        real_replace(a, b)

    monkeypatch.setattr("rl_inventory.data.prepare.os.replace", flaky)
    monkeypatch.setattr("rl_inventory.data.prepare.time.sleep", lambda _: None)
    replace_file(src, dst)
    assert len(calls) == 3
    assert dst.read_bytes() == b"data"


def test_replace_file_gives_up(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def locked(a: Path, b: Path) -> None:
        raise PermissionError("locked")

    monkeypatch.setattr("rl_inventory.data.prepare.os.replace", locked)
    monkeypatch.setattr("rl_inventory.data.prepare.time.sleep", lambda _: None)
    with pytest.raises(PermissionError):
        replace_file(tmp_path / "a", tmp_path / "b")


def test_all_null_event_column_stays_categorical(
    tmp_path: Path, m5: f.M5Fixture, base_config_path: Path
) -> None:
    from rl_inventory.data.validate import validate_processed

    calendar = m5.calendar.assign(event_name_2=None, event_type_2=None)
    raw = f.M5Fixture(calendar=calendar, sales=m5.sales, prices=m5.prices).write(tmp_path / "raw")
    prepare(raw, tmp_path / "processed", "dept_id", 4)
    frame = load_long(tmp_path / "processed")
    assert isinstance(frame["event_name_2"].dtype, pd.CategoricalDtype)
    assert frame["event_name_2"].isna().all()
    assert validate_processed(tmp_path / "processed").rows == f.expected_rows()
