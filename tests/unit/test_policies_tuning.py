"""Tests for baseline tuning and K calibration (rl_inventory.policies.tuning, calibrate_k)."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fixtures import engine_factory as ef
from fixtures.panel_factory import FIRST_DATE, TRAIN_END, grid_paths, split_overrides
from rl_inventory.config import Config, load_config
from rl_inventory.env.engine import EngineInputs
from rl_inventory.env.panel import PairPanel, panel_from_paths
from rl_inventory.env.scenario import Scenario, base_params, history_days
from rl_inventory.policies import tuning
from rl_inventory.policies.baselines import BaseStock, CappedBaseStock, SsPolicy
from rl_inventory.policies.calibrate_k import (
    CalibrationError,
    bisect_k,
    calibrate_k,
    median_velocity_item,
    read_calibrated_k,
    write_calibrated,
)
from rl_inventory.policies.tuning import (
    CommonRandomNumbers,
    TuningError,
    cached_params,
    candidate_grid,
    candidate_inputs,
    config_hash,
    draw_common_numbers,
    evaluate_candidates,
    policy_from_days,
    resolve_fixed_order_cost,
    tune,
    tune_policy,
    tuned_days,
)

FAST = (
    "baselines.tuning.n_years=1",
    "baselines.tuning.horizon_days=60",
    "baselines.tuning.n_jobs=1",
    "baselines.tuning.base_stock.target_days.step=2.0",
    "baselines.tuning.ss.reorder_days.step=3.0",
    "baselines.tuning.ss.target_days.step=4.0",
    "baselines.tuning.capped_base_stock.target_days.step=5.0",
    "baselines.tuning.capped_base_stock.cap_days.step=2.0",
)


def config(tmp_path: Path, *extra: str) -> Config:
    return ef.config(
        *split_overrides(),
        *FAST,
        f"baselines.results_dir={tmp_path / 'results'}",
        f"baselines.calibrated_path={tmp_path / 'calibrated.yaml'}",
        *extra,
    )


@pytest.fixture(scope="module")
def panel() -> PairPanel:
    return panel_from_paths(grid_paths(n_items=3, n_stores=2), FIRST_DATE, TRAIN_END)


# --- grids -----------------------------------------------------------------------------


def test_candidate_grids_follow_the_config() -> None:
    t = ef.config().baselines.tuning
    bs = candidate_grid("base_stock", t)
    assert bs["target_days"].tolist()[:3] == [1.0, 1.5, 2.0]
    assert len(bs) == 41
    ss = candidate_grid("ss", t)
    assert (ss["reorder_days"] < ss["target_days"]).all()
    assert len(ss) == sum(1 for s in range(15) for big in range(1, 22) if s < big)
    capped = candidate_grid("capped_base_stock", t)
    assert len(capped) == 21 * 12
    with pytest.raises(TuningError, match="unknown"):
        candidate_grid("newsvendor", t)


def test_policies_from_days_scale_by_mu() -> None:
    mu = np.array([2.0, 4.0])
    days = pd.DataFrame({"target_days": [3.0, 1.0], "reorder_days": [1.0, 0.0], "cap_days": [1, 2]})
    bs = policy_from_days("base_stock", days, mu)
    assert isinstance(bs, BaseStock)
    assert bs.target.tolist() == [6.0, 4.0]
    ss = policy_from_days("ss", days, mu)
    assert isinstance(ss, SsPolicy)
    assert ss.reorder_point.tolist() == [2.0, 0.0]
    capped = policy_from_days("capped_base_stock", days, mu)
    assert isinstance(capped, CappedBaseStock)
    assert capped.cap.tolist() == [2.0, 8.0]
    with pytest.raises(TuningError):
        policy_from_days("x", days, mu)


def test_config_rejects_bad_tuning_settings() -> None:
    with pytest.raises(ValueError, match="n_jobs"):
        ef.config("baselines.tuning.n_jobs=0")
    with pytest.raises(ValueError, match="stop"):
        ef.config("baselines.tuning.base_stock.target_days.stop=0.5")
    with pytest.raises(ValueError, match="k_bounds"):
        ef.config("baselines.calibration.k_bounds=[5, 1]")
    with pytest.raises(ValueError, match="multipliers"):
        ef.config("costs.fixed_order_cost_stress_multipliers=[0]")


# --- common random numbers -------------------------------------------------------------


def test_common_numbers_are_reproducible_and_inside_training(
    panel: PairPanel, tmp_path: Path
) -> None:
    cfg = config(tmp_path)
    a = draw_common_numbers(panel, cfg, n_years=2, horizon_days=60, seed=3)
    b = draw_common_numbers(panel, cfg, n_years=2, horizon_days=60, seed=3)
    assert a.starts == b.starts
    assert all(np.array_equal(x, y) for x, y in zip(a.demand, b.demand, strict=True))
    assert a.n_years == 2
    assert a.demand[0].shape == (panel.n_pairs, 60)
    train_end = panel.offset(cfg.data.split.train_end)
    assert all(s >= 28 and s + 60 - 1 <= train_end for s in a.starts)
    assert set(np.unique(a.delay[0])) <= {0, 1, 2}


def test_no_training_year_raises(panel: PairPanel, tmp_path: Path) -> None:
    with pytest.raises(TuningError, match="training window"):
        draw_common_numbers(panel, config(tmp_path), n_years=1, horizon_days=5000, seed=0)


def test_identical_candidates_cost_the_same(panel: PairPanel, tmp_path: Path) -> None:
    cfg = config(tmp_path, "costs.fixed_order_cost=1.0")
    crn = draw_common_numbers(panel, cfg, n_years=2, horizon_days=60, seed=7)
    grid = pd.DataFrame({"target_days": [5.0, 2.0, 5.0]})
    result = evaluate_candidates(panel, cfg, "base_stock", grid, crn)
    first = result[result["candidate"] == 0].reset_index(drop=True)
    third = result[result["candidate"] == 2].reset_index(drop=True)
    pd.testing.assert_frame_equal(first.drop(columns="candidate"), third.drop(columns="candidate"))
    other = result[result["candidate"] == 1].reset_index(drop=True)
    assert not np.allclose(first["cost"], other["cost"])
    assert (result["days"] == 120).all()


def test_candidate_copies_do_not_share_rules(panel: PairPanel, tmp_path: Path) -> None:
    cfg = config(tmp_path)
    inputs = EngineInputs.from_panel(
        panel, Scenario(start=40, length=10, params=base_params(cfg), shock=None), history_days(cfg)
    )
    copies = candidate_inputs(inputs, 3)
    n = panel.n_pairs
    assert copies.mu.shape == (3 * n,)
    assert copies.forecast_mean.shape == (3 * n, 10)
    assert len(set(copies.item_id)) == 3 * len(set(inputs.item_id))
    assert len(set(copies.supplier_id)) == 3 * len(set(inputs.supplier_id))
    assert copies.item_id[n].endswith("#1")
    np.testing.assert_array_equal(copies.store_id[:n], copies.store_id[n : 2 * n])


# --- recovering a known optimum --------------------------------------------------------


def test_tuning_recovers_the_optimum_of_a_deterministic_problem(
    panel: PairPanel, tmp_path: Path
) -> None:
    # Demand is 4 a day, the forecast is exact, every order takes 2 days and the
    # warehouse ships in full with no smoothing. The cheapest base-stock level that never
    # loses a sale covers the lead time plus one day: S = 3 * 4 = 12, so z = 3.
    cfg = config(
        tmp_path,
        "costs.fixed_order_cost=0",
        "env.warehouse.fill_rate=1.0",
        "env.smoothing.enabled=false",
    )
    n, days = panel.n_pairs, 80
    flat = dataclasses.replace(
        panel,
        forecast_mean=np.full_like(panel.forecast_mean, 4.0),
        mu=np.full(n, 4.0),
    )
    crn = CommonRandomNumbers(
        starts=(40,),
        horizon_days=days,
        demand=(np.full((n, days), 4, dtype=np.int64),),
        delay=(np.zeros((n, days), dtype=np.int64),),
    )
    table = tune_policy(flat, cfg, "base_stock", crn)
    assert table["target_days"].tolist() == [3.0] * n
    assert table["target"].tolist() == [12.0] * n
    assert table["fill_rate"].tolist() == [1.0] * n
    assert (table["orders_per_week"] > 6).all()


# --- the tune entry point and its cache ------------------------------------------------


def test_tune_writes_and_reads_the_cache(
    panel: PairPanel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = config(tmp_path, "costs.fixed_order_cost=0.5")
    table = tune(panel, cfg)
    assert set(table["policy"]) == set(tuning.TUNABLE)
    assert len(table) == 3 * panel.n_pairs
    assert (table["config_hash"] == config_hash(cfg, panel)).all()
    assert (table["fixed_order_cost"] == 0.5).all()
    ss = table[table["policy"] == "ss"]
    assert (ss["reorder_point"] < ss["target"]).all()
    assert table[table["policy"] == "base_stock"]["cap"].isna().all()
    path = cfg.baselines.results_dir / tuning.PARAMS_FILE
    assert path.is_file()

    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("should read the cache")

    monkeypatch.setattr(tuning, "tune_policy", boom)
    again = tune(panel, cfg)
    pd.testing.assert_frame_equal(again, table)
    days = tuned_days(again, "ss", panel)
    assert list(days.columns) == ["reorder_days", "target_days"]
    assert len(cached_params(panel, cfg, "base_stock")) == panel.n_pairs


def test_worker_settings_do_not_change_the_cache_key(panel: PairPanel, tmp_path: Path) -> None:
    a = config(tmp_path, "costs.fixed_order_cost=0.5")
    b = config(
        tmp_path,
        "costs.fixed_order_cost=0.5",
        "baselines.tuning.n_jobs=2",
        "baselines.tuning.chunk_slots=7",
    )
    assert config_hash(a, panel) == config_hash(b, panel)


def test_a_new_config_adds_rows_under_its_own_hash(panel: PairPanel, tmp_path: Path) -> None:
    a = config(tmp_path, "costs.fixed_order_cost=0.5")
    b = config(tmp_path, "costs.fixed_order_cost=2.0")
    assert config_hash(a, panel) != config_hash(b, panel)
    tune(panel, a, names=["base_stock"])
    tune(panel, b, names=["base_stock"])
    stored = pd.read_parquet(a.baselines.results_dir / tuning.PARAMS_FILE)
    assert stored["config_hash"].nunique() == 2
    forced = tune(panel, b, names=["base_stock"], force=True)
    assert len(forced) == panel.n_pairs
    assert len(pd.read_parquet(a.baselines.results_dir / tuning.PARAMS_FILE)) == 2 * panel.n_pairs


def test_missing_tuned_parameters_raise(panel: PairPanel, tmp_path: Path) -> None:
    cfg = config(tmp_path, "costs.fixed_order_cost=0.5")
    with pytest.raises(TuningError, match="baselines tune"):
        cached_params(panel, cfg, "ss")
    table = tune(panel, cfg, names=["base_stock"])
    with pytest.raises(TuningError, match="no tuned ss"):
        tuned_days(table, "ss", panel)
    with pytest.raises(TuningError, match="unknown"):
        tune(panel, cfg, names=["newsvendor"])


def test_fixed_order_cost_is_resolved_from_the_calibrated_file(tmp_path: Path) -> None:
    cfg = config(tmp_path)
    assert cfg.costs.fixed_order_cost is None
    with pytest.raises(TuningError, match="calibrate-k"):
        resolve_fixed_order_cost(cfg)
    cfg.baselines.calibrated_path.write_text("costs:\n  fixed_order_cost: 1.25\n")
    assert resolve_fixed_order_cost(cfg).costs.fixed_order_cost == 1.25
    set_k = config(tmp_path, "costs.fixed_order_cost=3")
    assert resolve_fixed_order_cost(set_k) is set_k


@pytest.mark.slow
def test_parallel_tuning_matches_serial(panel: PairPanel, tmp_path: Path) -> None:
    cfg = config(tmp_path, "costs.fixed_order_cost=0.5", "baselines.tuning.chunk_slots=12")
    crn = draw_common_numbers(panel, cfg, n_years=1, horizon_days=60, seed=1)
    serial = tune_policy(panel, cfg, "base_stock", crn, n_jobs=1)
    parallel = tune_policy(panel, cfg, "base_stock", crn, n_jobs=2)
    pd.testing.assert_frame_equal(serial, parallel)


# --- K calibration ---------------------------------------------------------------------


def test_bisection_converges_on_a_monotone_toy_problem() -> None:
    result = bisect_k(
        lambda k: 10.0 / (1.0 + k),
        target=2.0,
        tolerance=0.01,
        bounds=(0.01, 100.0),
        max_iterations=40,
    )
    assert result.converged
    assert abs(result.k - 4.0) < 0.05
    assert abs(result.value - 2.0) <= 0.01
    assert 0 < result.iterations < 40
    assert len(result.history) == result.iterations + 2
    ks = [k for k, _ in result.history[2:]]
    assert all(0.01 < k < 100 for k in ks)


def test_bisection_at_the_bounds() -> None:
    low = bisect_k(lambda k: 1.0, target=2.0, tolerance=0.1, bounds=(1, 10), max_iterations=5)
    assert (low.k, low.iterations, low.converged) == (1, 0, False)
    high = bisect_k(lambda k: 9.0, target=2.0, tolerance=0.1, bounds=(1, 10), max_iterations=5)
    assert (high.k, high.converged) == (10, False)


def test_bisection_returns_the_best_point_when_out_of_iterations() -> None:
    result = bisect_k(
        lambda k: 10.0 / (1.0 + k), target=2.0, tolerance=1e-9, bounds=(0.01, 100), max_iterations=3
    )
    assert not result.converged
    assert result.iterations == 3
    best = min(result.history, key=lambda kv: abs(kv[1] - 2.0))
    assert result.k == best[0]


def test_median_velocity_item(panel: PairPanel) -> None:
    item = median_velocity_item(panel)
    means = {i: panel.mu[panel.item_id == i].mean() for i in np.unique(panel.item_id)}
    ordered = sorted(means, key=means.__getitem__)
    assert item == ordered[1]


def test_calibrate_k_writes_a_mergeable_file(panel: PairPanel, tmp_path: Path) -> None:
    cfg = config(tmp_path, "baselines.calibration.max_iterations=4")
    result = calibrate_k(panel, cfg)
    assert cfg.baselines.calibration.k_bounds[0] <= result.fixed_order_cost
    assert result.fixed_order_cost <= cfg.baselines.calibration.k_bounds[1]
    assert result.n_pairs == 2
    assert result.item_id == median_velocity_item(panel)
    assert result.iterations <= 4
    write_calibrated(cfg.baselines.calibrated_path, result, cfg)
    text = cfg.baselines.calibrated_path.read_text()
    assert "stress runs: 0.5 K" in text
    assert f"config_hash: {result.config_hash}" in text
    k = read_calibrated_k(cfg.baselines.calibrated_path)
    assert math.isclose(k, result.fixed_order_cost, rel_tol=1e-5)
    merged = load_config(cfg.baselines.calibrated_path, base_path=ef.BASE_CONFIG)
    assert merged.costs.fixed_order_cost == k


def test_read_calibrated_k_rejects_a_bad_file(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("costs:\n  fixed_order_cost: -1\n")
    with pytest.raises(CalibrationError):
        read_calibrated_k(path)
    path.write_text("[]\n")
    with pytest.raises(CalibrationError):
        read_calibrated_k(path)
