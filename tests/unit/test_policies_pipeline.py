"""End-to-end tests of ``rl-inventory baselines`` on synthetic demand paths."""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fixtures import engine_factory as ef
from fixtures.panel_factory import grid_paths, split_overrides
from rl_inventory.cli import EXIT_FAILURE, EXIT_OK, main
from rl_inventory.config import Config
from rl_inventory.demand.pipeline import DEMAND_PATHS_FILE
from rl_inventory.env.panel import PairPanel
from rl_inventory.policies.baselines import ForecastNewsvendor
from rl_inventory.policies.pipeline import POLICIES, build_policy, load_panel
from rl_inventory.policies.simulate import SimulationError, period_scenario, simulate_period
from rl_inventory.policies.tuning import PARAMS_FILE, TuningError

FAST = [
    "baselines.tuning.n_years=1",
    "baselines.tuning.horizon_days=60",
    "baselines.tuning.n_jobs=1",
    "baselines.tuning.base_stock.target_days.step=2.0",
    "baselines.tuning.ss.reorder_days.step=3.0",
    "baselines.tuning.ss.target_days.step=4.0",
    "baselines.tuning.capped_base_stock.target_days.step=5.0",
    "baselines.tuning.capped_base_stock.cap_days.step=2.0",
    "baselines.calibration.max_iterations=3",
    "env.episode_length=30",
]


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    processed = tmp_path / "processed"
    processed.mkdir()
    grid_paths(n_items=3, n_stores=2).to_parquet(processed / DEMAND_PATHS_FILE, index=False)
    return tmp_path


def overrides(workdir: Path) -> list[str]:
    items = [
        *split_overrides(),
        *FAST,
        f"data.processed_dir={workdir / 'processed'}",
        f"baselines.results_dir={workdir / 'results'}",
        f"baselines.calibrated_path={workdir / 'calibrated.yaml'}",
    ]
    return [arg for item in items for arg in ("--set", item)]


def cli(workdir: Path, *args: str) -> int:
    return main(["baselines", *args, *overrides(workdir)])


def test_calibrate_tune_simulate(workdir: Path) -> None:
    assert cli(workdir, "calibrate-k") == EXIT_OK
    assert (workdir / "calibrated.yaml").is_file()
    summary = json.loads((workdir / "results" / "calibration.json").read_text())
    assert {"fixed_order_cost", "orders_per_week", "iterations", "item_id"} <= set(summary)
    assert cli(workdir, "tune") == EXIT_OK
    params = pd.read_parquet(workdir / "results" / PARAMS_FILE)
    assert (params["fixed_order_cost"] == summary["fixed_order_cost"]).all()
    for policy in POLICIES:
        for period in ("train", "holdout"):
            code = cli(workdir, "simulate", "--policy", policy, "--period", period)
            assert code == EXIT_OK
            out = workdir / "results" / f"simulate_{policy}_{period}.json"
            metrics = json.loads(out.read_text())
            assert metrics["policy"] == policy
            assert metrics["period"] == period
            assert metrics["days"] == 30
            assert 0 <= metrics["worst_store_fill_rate"] <= 1
    holdout = json.loads((workdir / "results" / "simulate_ss_holdout.json").read_text())
    assert holdout["start_date"] == "2012-04-03"


def test_tune_before_calibrating_fails(workdir: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR):
        assert cli(workdir, "tune") == EXIT_FAILURE
    assert "calibrate-k" in caplog.text


def test_simulate_before_tuning_fails(workdir: Path, caplog: pytest.LogCaptureFixture) -> None:
    (workdir / "calibrated.yaml").write_text("costs:\n  fixed_order_cost: 0.5\n")
    with caplog.at_level(logging.ERROR):
        code = cli(workdir, "simulate", "--policy", "fallback", "--period", "train")
    assert code == EXIT_FAILURE
    assert "baselines tune" in caplog.text
    assert cli(workdir, "simulate", "--policy", "newsvendor", "--period", "train") == EXIT_OK


def test_missing_demand_paths_fail(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR):
        assert cli(tmp_path, "calibrate-k") == EXIT_FAILURE
    assert "demand fit" in caplog.text


def test_simulate_needs_policy_and_period(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["baselines", "simulate", "--policy", "magic", "--period", "train"])
    assert "invalid choice" in capsys.readouterr().err


def _panel(workdir: Path, *extra: str) -> tuple[PairPanel, Config]:
    cfg = ef.config(
        *split_overrides(),
        *FAST,
        f"data.processed_dir={workdir / 'processed'}",
        f"baselines.results_dir={workdir / 'results'}",
        *extra,
    )
    return load_panel(cfg), cfg


def test_build_policy_rejects_unknown_names(workdir: Path) -> None:
    panel, cfg = _panel(workdir)
    with pytest.raises(TuningError, match="unknown policy"):
        build_policy("magic", cfg, panel)


def test_holdout_must_fit_the_panel(workdir: Path) -> None:
    panel, cfg = _panel(
        workdir, "data.split.holdout_start=2013-01-01", "data.split.holdout_end=2013-02-01"
    )
    with pytest.raises(SimulationError, match="does not fit"):
        period_scenario(panel, cfg, "holdout", np.random.default_rng(0))


def test_a_period_without_forecasts_is_rejected(workdir: Path) -> None:
    panel, cfg = _panel(workdir)
    holes = panel.forecast_mean.copy()
    holes[:, 440] = np.nan
    broken = dataclasses.replace(panel, forecast_mean=holes)
    with pytest.raises(SimulationError, match="no forecast"):
        simulate_period(ForecastNewsvendor(), broken, cfg, "holdout")
