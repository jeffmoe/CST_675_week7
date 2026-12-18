"""End-to-end tests of ``rl-inventory decensor``, ``demand fit`` and ``demand gate-a``."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import fixture_overrides
from fixtures import m5_factory as f
from rl_inventory.cli import DEMAND_ACTIONS, EXIT_FAILURE, EXIT_GATE_FAILED, EXIT_OK, main
from rl_inventory.config import Config
from rl_inventory.demand import pipeline as p

FAST_MODEL = ["demand.forecast.num_boost_round=20", "demand.forecast.min_data_in_leaf=5"]
LOOSE_GATE = [
    "demand.gate_a.weekly_mape_max=10",
    "demand.gate_a.ks_max=1",
    "demand.gate_a.snap_uplift_abs_diff_max=10",
]


@pytest.fixture
def cli_args(tmp_path: Path, raw_dir: Path) -> list[str]:
    overrides = [
        *fixture_overrides(raw_dir, tmp_path / "processed"),
        f"demand.results_dir={(tmp_path / 'results').as_posix()}",
        *FAST_MODEL,
    ]
    return [arg for item in overrides for arg in ("--set", item)]


def results(tmp_path: Path, name: str) -> dict[str, object]:
    data: dict[str, object] = json.loads((tmp_path / "results" / name).read_text("utf-8"))
    return data


def loose(args: list[str]) -> list[str]:
    return [*args, *[a for item in LOOSE_GATE for a in ("--set", item)]]


def test_demand_actions_listed() -> None:
    assert list(DEMAND_ACTIONS) == ["fit", "gate-a"]


def test_demand_requires_an_action(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["demand"])
    assert exc.value.code == 2
    assert "required" in capsys.readouterr().err


def test_full_chain(tmp_path: Path, cli_args: list[str]) -> None:
    assert main(["data", "prepare", *cli_args]) == EXIT_OK
    assert main(["data", "sample", *cli_args]) == EXIT_OK
    assert main(["decensor", *cli_args]) == EXIT_OK

    decensored = pd.read_parquet(tmp_path / "processed" / p.DECENSORED_FILE)
    assert len(decensored) == f.expected_rows()
    assert {"sales", "demand_decensored", "stockout_flag", "segment"} <= set(decensored.columns)
    # The planted stockout (FOODS_1_001 at CA_1, d 40-49) is found and filled.
    planted = decensored[
        (decensored["store_id"] == f.STOCKOUT_STORE)
        & (decensored["item_id"] == f.STOCKOUT_ITEM)
        & decensored["d"].isin(list(f.STOCKOUT_DAYS))
    ]
    assert planted["stockout_flag"].all()
    assert (planted["sales"] == 0).all()
    assert (planted["demand_decensored"] > 0).all()

    report = results(tmp_path, p.DECENSOR_REPORT_FILE)
    assert report["sample_mode"] == "sample"
    sens = report["sensitivity"]
    assert isinstance(sens, list)
    assert [s["p_threshold"] for s in sens] == [0.005, 0.01, 0.05]

    assert main(["demand", "fit", *cli_args]) == EXIT_OK
    paths = pd.read_parquet(tmp_path / "processed" / p.DEMAND_PATHS_FILE)
    assert len(paths) == len(decensored)
    assert {"forecast_mean", "dispersion", "mu"} <= set(paths.columns)
    assert (tmp_path / "results" / p.MODEL_FILE).is_file()
    metrics = results(tmp_path, p.FORECAST_METRICS_FILE)
    assert {"model", "seasonal_naive", "model_better", "by_cat_id"} <= set(metrics)

    assert main(["demand", "gate-a", *loose(cli_args)]) == EXIT_OK
    gate = results(tmp_path, p.GATE_A_FILE)
    assert gate["passed"] is True
    assert gate["seed"] == 20261209

    strict = [*cli_args, "--set", "demand.gate_a.ks_max=0.0001"]
    assert main(["demand", "gate-a", *strict]) == EXIT_GATE_FAILED == 3
    assert results(tmp_path, p.GATE_A_FILE)["passed"] is False


def test_decensor_needs_a_sample(
    cli_args: list[str], prepared: Config, caplog: pytest.LogCaptureFixture
) -> None:
    del prepared
    with caplog.at_level(logging.ERROR, logger="rl_inventory.cli"):
        assert main(["decensor", *cli_args]) == EXIT_FAILURE
    assert "decensor failed" in caplog.text
    assert "rl-inventory data sample" in caplog.text


def test_fit_needs_decensored_data(cli_args: list[str], caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger="rl_inventory.cli"):
        assert main(["demand", "fit", *cli_args]) == EXIT_FAILURE
    assert "demand fit failed" in caplog.text
    assert "rl-inventory decensor" in caplog.text


def test_gate_needs_demand_paths(cli_args: list[str], caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger="rl_inventory.cli"):
        assert main(["demand", "gate-a", *cli_args]) == EXIT_FAILURE
    assert "rl-inventory demand fit" in caplog.text


def test_write_json_replaces_non_finite_numbers(tmp_path: Path) -> None:
    path = p.write_json(
        tmp_path / "a" / "b.json",
        {"nan": math.nan, "inf": [math.inf, np.float32(1.5)], "n": np.int64(3), "t": (1, 2)},
    )
    data = json.loads(path.read_text("utf-8"))
    assert data == {"nan": None, "inf": [None, 1.5], "n": 3, "t": [1, 2]}
