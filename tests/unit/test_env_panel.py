"""Tests for arranging demand paths as a panel (rl_inventory.env.panel)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from fixtures.panel_factory import FIRST_DATE, N_DAYS, TRAIN_END, synthetic_paths
from rl_inventory.env.panel import PanelError, panel_from_paths


def test_shapes_and_ids() -> None:
    panel = panel_from_paths(synthetic_paths(n_pairs=4), FIRST_DATE, TRAIN_END)
    assert (panel.n_pairs, panel.n_days) == (4, N_DAYS)
    assert panel.forecast_mean.shape == (4, N_DAYS)
    assert panel.events.shape == (N_DAYS, 4)
    assert panel.dates[0] == np.datetime64(FIRST_DATE)
    assert list(panel.store_id) == sorted(panel.store_id) or len(set(panel.item_id)) == 4
    assert set(panel.cat_id) <= {"FOODS", "HOBBIES", "HOUSEHOLD"}
    assert (panel.supplier_id == panel.dept_id).all()
    assert panel.events[:, 3].sum() == len(range(0, N_DAYS, 30))  # Sporting every 30 days


def test_rows_land_in_the_right_cells() -> None:
    paths = synthetic_paths(n_pairs=2)
    panel = panel_from_paths(paths, FIRST_DATE, TRAIN_END)
    row = paths.iloc[123]
    i = int(np.flatnonzero(panel.item_id == row["item_id"])[0])
    d = panel.day_index(row["date"].date())
    assert panel.forecast_mean[i, d] == pytest.approx(row["forecast_mean"])
    assert panel.demand[i, d] == pytest.approx(row["demand_decensored"])
    assert panel.mu[i] == pytest.approx(row["mu"])


def test_missing_days_are_nan_and_first_valid_day() -> None:
    paths = synthetic_paths(n_pairs=2)
    late = paths["item_id"] == paths["item_id"].iloc[0]
    paths = paths[~(late & (paths["date"] < pd.Timestamp(FIRST_DATE + dt.timedelta(days=40))))]
    panel = panel_from_paths(paths, FIRST_DATE, TRAIN_END)
    i = int(np.flatnonzero(panel.item_id == paths["item_id"].iloc[0])[0])
    assert np.isnan(panel.forecast_mean[i, :40]).all()
    assert panel.first_valid_day()[i] == 40
    assert panel.first_valid_day()[1 - i] == 0


def test_unit_price_is_the_training_median() -> None:
    paths = synthetic_paths(n_pairs=1)
    paths.loc[paths.index[:10], "sell_price"] = 100.0  # in training, minority
    paths.loc[paths["date"] > pd.Timestamp(TRAIN_END), "sell_price"] = 50.0
    panel = panel_from_paths(paths, FIRST_DATE, TRAIN_END)
    assert panel.unit_price[0] == pytest.approx(paths["sell_price"].iloc[20])


def test_unit_price_falls_back_to_all_days() -> None:
    paths = synthetic_paths(n_pairs=1)
    panel = panel_from_paths(paths, dt.date(2030, 1, 1), dt.date(2030, 2, 1))
    assert panel.unit_price[0] == pytest.approx(paths["sell_price"].iloc[0])


def test_select_and_supplier_fallback() -> None:
    paths = synthetic_paths(n_pairs=3).drop(columns="supplier_id")
    panel = panel_from_paths(paths, FIRST_DATE, TRAIN_END)
    one = panel.select([2])
    assert one.n_pairs == 1
    assert one.item_id[0] == panel.item_id[2]
    assert one.forecast_mean.shape == (1, N_DAYS)
    assert (panel.supplier_id == panel.dept_id).all()


def test_day_index_bounds() -> None:
    panel = panel_from_paths(synthetic_paths(n_pairs=1), FIRST_DATE, TRAIN_END)
    assert panel.day_index(FIRST_DATE) == 0
    assert panel.offset(FIRST_DATE - dt.timedelta(days=3)) == -3
    with pytest.raises(PanelError, match="outside"):
        panel.day_index(FIRST_DATE - dt.timedelta(days=1))


def test_errors() -> None:
    paths = synthetic_paths(n_pairs=1)
    with pytest.raises(PanelError, match="price_change_vs_4wk"):
        panel_from_paths(paths.drop(columns="price_change_vs_4wk"), FIRST_DATE, TRAIN_END)
    with pytest.raises(PanelError, match="empty"):
        panel_from_paths(paths.iloc[0:0], FIRST_DATE, TRAIN_END)
    with pytest.raises(PanelError, match="more than one row"):
        panel_from_paths(pd.concat([paths, paths.iloc[:1]]), FIRST_DATE, TRAIN_END)
    bad = paths.assign(sell_price=0.0)
    with pytest.raises(PanelError, match="positive price"):
        panel_from_paths(bad, FIRST_DATE, TRAIN_END)
