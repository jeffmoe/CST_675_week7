"""Tests for ``scripts/reproduce.py`` and the ``make reproduce-local`` target."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import pytest

from rl_inventory.cli import build_parser
from rl_inventory.config import load_config

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "reproduce.py"

EXPECTED_ORDER = [
    "data download",
    "data prepare",
    "data validate",
    "data sample",
    "decensor",
    "demand fit",
    "demand gate-a",
    "baselines calibrate-k",
    "baselines tune",
    "train",
    "evaluate",
    "report build",
]


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("reproduce", SCRIPT)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["reproduce"] = module
    spec.loader.exec_module(module)
    return module


rp = _load()


def test_steps_run_in_the_pipeline_order() -> None:
    plan = rp.steps()
    assert [s.name for s in plan] == EXPECTED_ORDER
    commands = [
        s.args[: 2 if s.args[0] in {"data", "demand", "baselines", "report"} else 1] for s in plan
    ]
    assert [" ".join(c) for c in commands] == EXPECTED_ORDER


def test_every_step_parses_with_the_real_cli() -> None:
    parser = build_parser()
    for step in rp.steps():
        args = parser.parse_args(list(step.args))
        assert args.config == Path("configs/smoke.yaml")


def test_every_output_goes_under_the_out_dir() -> None:
    plan = rp.steps(out_dir="results/repro-test", run_id="r1")
    for step in plan:
        sets = [step.args[i + 1] for i, a in enumerate(step.args) if a == "--set"]
        paths = [v.split("=", 1)[1] for v in sets if v.split("=", 1)[0].endswith(("_dir", "_path"))]
        assert paths
        assert all(p.startswith("results/repro-test/") for p in paths), step.name
    evaluate = plan[EXPECTED_ORDER.index("evaluate")]
    assert evaluate.args[-5:] == (
        "--model",
        "results/repro-test/training/r1/model",
        "--run-id",
        "r1",
        "--stress",
    )
    report = plan[-1]
    assert "report.aws_inputs=false" in report.args
    assert "report.run_id=r1" in report.args


def test_the_overrides_load_into_a_valid_config() -> None:
    step = rp.steps()[-1]
    sets = [step.args[i + 1] for i, a in enumerate(step.args) if a == "--set"]
    config = load_config(ROOT / "configs" / "smoke.yaml", sets)
    report = config.require_report()
    assert report.aws_inputs is False
    assert report.out_dir == Path("results/reproduce/report")
    assert config.baselines.calibrated_path == Path("results/reproduce/calibrated.yaml")
    assert config.require_training().run_dir == Path("results/reproduce/training/smoke")


def test_dry_run_lists_every_step_and_runs_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    def runner(argv: Sequence[str]) -> int:
        raise AssertionError("dry run must not run anything")

    assert rp.run(rp.steps(), dry_run=True, runner=runner) == 0
    out = capsys.readouterr().out
    numbered = [line for line in out.splitlines() if line.startswith("[")]
    assert numbered == [f"[{i}/12] {name}" for i, name in enumerate(EXPECTED_ORDER, start=1)]
    assert "rl-inventory data download --config configs/smoke.yaml" in out
    assert "12 steps (dry run: nothing was run)" in out


def test_run_stops_at_the_first_failure(capsys: pytest.CaptureFixture[str]) -> None:
    calls: list[list[str]] = []

    def runner(argv: Sequence[str]) -> int:
        calls.append(list(argv))
        return 3 if argv[3:5] == ["demand", "gate-a"] else 0

    ticks = iter(float(i) for i in range(100))
    assert rp.run(rp.steps(), runner=runner, clock=lambda: next(ticks)) == 3
    assert len(calls) == EXPECTED_ORDER.index("demand gate-a") + 1
    assert calls[0][:3] == [sys.executable, "-m", "rl_inventory.cli"]
    assert "step 7/12 (demand gate-a) failed with exit code 3" in capsys.readouterr().out


def test_run_reports_success(capsys: pytest.CaptureFixture[str]) -> None:
    assert rp.run(rp.steps()[:2], runner=lambda argv: 0) == 0
    assert "all 2 steps passed" in capsys.readouterr().out


def test_main_dry_run_and_from_step(capsys: pytest.CaptureFixture[str]) -> None:
    assert rp.main(["--dry-run", "--from-step", "train"]) == 0
    out = capsys.readouterr().out
    assert "[1/3] train" in out
    assert "[3/3] report build" in out


def test_main_rejects_an_unknown_step_or_config() -> None:
    with pytest.raises(SystemExit):
        rp.main(["--dry-run", "--from-step", "nope"])
    with pytest.raises(SystemExit):
        rp.main(["--dry-run", "--config", "configs/missing.yaml"])


def test_main_runs_steps_through_the_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Sequence[str]] = []

    def fake(argv: Sequence[str]) -> int:
        seen.append(argv)
        return 1

    monkeypatch.setattr(rp, "_run", fake)
    assert rp.main(["--from-step", "report build"]) == 1
    assert len(seen) == 1


def test_the_default_runner_returns_the_exit_code() -> None:
    assert rp._run([sys.executable, "-c", "raise SystemExit(4)"]) == 4


MAKE = shutil.which("make") or os.environ.get("MAKE_EXE")


@pytest.mark.skipif(MAKE is None, reason="GNU make is not on PATH")
@pytest.mark.parametrize("flag", ["--dry-run", "-n"])
def test_make_dry_run_lists_every_step_in_order(flag: str) -> None:
    assert MAKE is not None
    env = {**os.environ, "PYTHON": sys.executable}
    env.pop("DRY_RUN", None)
    out = subprocess.run(  # noqa: S603 - make and this interpreter, fixed args
        [MAKE, "--no-print-directory", "reproduce-local", flag, f"PYTHON={sys.executable}"],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    numbered = [line for line in out.splitlines() if line.startswith("[")]
    assert numbered == [f"[{i}/12] {name}" for i, name in enumerate(EXPECTED_ORDER, start=1)]
    assert "dry run: nothing was run" in out
