"""Tests for the rl-inventory CLI stubs."""

from __future__ import annotations

import logging
import subprocess
import sys

import pytest

from rl_inventory import __version__
from rl_inventory.cli import EXIT_NOT_IMPLEMENTED, SUBCOMMANDS, build_parser, main

EXPECTED = ["data", "decensor", "train", "evaluate", "deploy", "teardown"]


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


@pytest.mark.parametrize("command", EXPECTED)
def test_subcommand_help(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main([command, "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert f"rl-inventory {command}" in out
    assert "--config" in out
    assert "--set" in out


@pytest.mark.parametrize("command", EXPECTED)
def test_stub_logs_and_exits_2(command: str, caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.ERROR, logger="rl_inventory.cli"):
        code = main([command, "--set", "env.floor=0.95"])
    assert code == EXIT_NOT_IMPLEMENTED == 2
    assert "not implemented" in caplog.text
    assert command in caplog.text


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
        [sys.executable, "-m", "rl_inventory.cli", "train"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "not implemented" in result.stderr
