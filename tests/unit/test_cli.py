"""Tests for the rl-inventory CLI: the data pipeline commands and the remaining stubs."""

from __future__ import annotations

import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import fixture_overrides
from fixtures import m5_factory as f
from rl_inventory import __version__
from rl_inventory.cli import (
    DATA_ACTIONS,
    EXIT_NOT_IMPLEMENTED,
    SUBCOMMANDS,
    build_parser,
    main,
)
from rl_inventory.data import schema
from rl_inventory.data.download import DownloadReport, KaggleCredentialsError

EXPECTED = [
    "data",
    "decensor",
    "demand",
    "baselines",
    "train",
    "plot-training",
    "evaluate",
    "experiments",
    "report",
    "aws",
    "deploy",
    "teardown",
]
STUBS = ["deploy"]
ACTIONS = ["download", "prepare", "validate", "sample"]


def test_subcommand_set() -> None:
    assert list(SUBCOMMANDS) == EXPECTED


def test_top_level_help_lists_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "usage: rl-inventory" in out
    for name in EXPECTED:
        assert name in out


@pytest.mark.parametrize("command", STUBS)
def test_subcommand_help(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main([command, "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert f"rl-inventory {command}" in out
    assert "--config" in out
    assert "--set" in out


@pytest.mark.parametrize("command", STUBS)
def test_stub_logs_and_exits_2(command: str, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger="rl_inventory.cli"):
        code = main([command, "--set", "env.floor=0.95"])
    assert code == EXIT_NOT_IMPLEMENTED == 2
    assert "not implemented" in caplog.text
    assert command in caplog.text


def test_teardown_runs_the_aws_teardown(monkeypatch: pytest.MonkeyPatch) -> None:
    from rl_inventory import cli

    seen: list[list[str]] = []
    monkeypatch.setattr(cli, "teardown_main", lambda argv: seen.append(list(argv)) or 0)
    assert main(["teardown", "--dry-run", "--region", "eu-west-1"]) == 0
    assert seen == [["--dry-run", "--region", "eu-west-1"]]


def test_teardown_help(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["teardown", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "--keep-data" in out
    assert "--dry-run" in out


def test_no_subcommand_is_usage_error(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
    assert "required" in capsys.readouterr().err


def test_unknown_subcommand_is_usage_error() -> None:
    with pytest.raises(SystemExit) as exc:
        main(["fly"])
    assert exc.value.code == 2


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_overrides_are_collected() -> None:
    args = build_parser().parse_args(["train", "--set", "a=1", "--set", "b.c=2"])
    assert args.overrides == ["a=1", "b.c=2"]
    assert args.config is None


def test_console_script_module_entry() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "rl_inventory.cli", "deploy"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "not implemented" in result.stderr


# --- data pipeline ------------------------------------------------------------------


def test_data_actions() -> None:
    assert list(DATA_ACTIONS) == ACTIONS


def test_data_help_lists_actions(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["data", "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for action in ACTIONS:
        assert action in out


@pytest.mark.parametrize("action", ACTIONS)
def test_data_action_help(action: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["data", action, "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert f"rl-inventory data {action}" in out
    assert "--config" in out
    assert "--set" in out


def test_data_requires_action(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["data"])
    assert exc.value.code == 2
    assert "required" in capsys.readouterr().err


def _args(raw: Path, processed: Path) -> list[str]:
    return [arg for o in fixture_overrides(raw, processed) for arg in ("--set", o)]


def test_data_prepare_validate_sample_end_to_end(
    tmp_path: Path, raw_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    processed = tmp_path / "processed"
    args = _args(raw_dir, processed)
    with caplog.at_level(logging.INFO):
        assert main(["data", "prepare", *args]) == 0
        assert main(["data", "validate", *args]) == 0
        assert main(["data", "sample", *args, "--set", "data.sample.n_items_per_stratum=1"]) == 0
    rows = f.expected_rows()
    assert f"prepared {rows} rows for 3 stores" in caplog.text
    assert f"validated {rows} rows, 18 series across 3 stores" in caplog.text
    assert (processed / schema.SAMPLES_DIR / "sample" / schema.SAMPLE_ITEMS_FILE).is_file()


def test_data_validate_failure_exits_1(
    tmp_path: Path, raw_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    processed = tmp_path / "processed"
    args = _args(raw_dir, processed)
    assert main(["data", "prepare", *args]) == 0
    path = schema.partition_dir(processed, "CA_2") / schema.PART_FILE
    part = pd.read_parquet(path)
    part.loc[part.index[0], "snap"] = np.int8(7)
    part.to_parquet(path, index=False)
    assert main(["data", "validate", *args]) == 1
    assert "data validate failed" in caplog.text
    assert "[CA_2]" in caplog.text


def test_data_prepare_without_raw_files(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    assert main(["data", "prepare", *_args(tmp_path / "none", tmp_path / "p")]) == 1
    assert "rl-inventory data download" in caplog.text


def test_data_bad_config_exits_1(caplog: pytest.LogCaptureFixture) -> None:
    assert main(["data", "validate", "--set", "data.sample.mode=huge"]) == 1
    assert "data validate failed" in caplog.text


def test_data_download_uses_config(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    seen: dict[str, object] = {}

    def fake(
        raw: Path, competition: str, files: tuple[str, ...], *, rules_url: str
    ) -> DownloadReport:
        seen.update(raw=raw, competition=competition, files=files, rules_url=rules_url)
        return DownloadReport(downloaded=files[:1], skipped=files[1:])

    monkeypatch.setattr("rl_inventory.cli.download_m5", fake)
    with caplog.at_level(logging.INFO):
        code = main(["data", "download", "--set", f"data.raw_dir={tmp_path.as_posix()}"])
    assert code == 0
    assert seen["raw"] == tmp_path
    assert seen["competition"] == "m5-forecasting-accuracy"
    assert seen["files"] == ("calendar.csv", "sell_prices.csv", "sales_train_evaluation.csv")
    assert seen["rules_url"] == "https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules"
    assert "1 fetched, 2 already up to date" in caplog.text


def test_data_download_credentials_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fake(*_: object, **__: object) -> DownloadReport:
        msg = "Kaggle credentials not found: ~/.kaggle/kaggle.json is missing"
        raise KaggleCredentialsError(msg)

    monkeypatch.setattr("rl_inventory.cli.download_m5", fake)
    assert main(["data", "download"]) == 1
    assert "kaggle.json is missing" in caplog.text
