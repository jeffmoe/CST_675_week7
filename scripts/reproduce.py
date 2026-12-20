#!/usr/bin/env python3
"""Reproduce the pipeline locally, step by step, stopping at the first failure.

Usage::

    python scripts/reproduce.py --dry-run          # list every step and its command
    python scripts/reproduce.py                    # run them (make reproduce-local)
    python scripts/reproduce.py --from-step train  # resume at a step

The steps follow docs/reproduce.md: data download, prepare, validate and sample;
decensor; demand fit and Gate A; baselines calibrate-k and tune; a training run on the
smoke config; the holdout evaluation with stress tests; and the report build.

Every output goes under ``--out-dir`` (default ``results/reproduce``) through ``--set``
overrides, so a reproduction never overwrites ``data/processed``, the real results, or
the tracked ``configs/calibrated.yaml``. Only the raw download is shared with
``data/raw``, and ``data download`` skips files that match its manifest. The report is
built with ``report.aws_inputs=false``: the SageMaker, CloudWatch and endpoint parts need
AWS (docs/reproduce.md, part 2).
"""

from __future__ import annotations

import argparse
import dataclasses
import shlex
import subprocess  # nosec B404 - argv lists only, never a shell
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

DEFAULT_CONFIG = "configs/smoke.yaml"
DEFAULT_OUT_DIR = "results/reproduce"
DEFAULT_RUN_ID = "smoke"
TEMPLATE = "docs/report/report.md.j2"


@dataclasses.dataclass(frozen=True)
class Step:
    """One pipeline step: a short name and the ``rl-inventory`` arguments it runs."""

    name: str
    args: tuple[str, ...]

    def display(self) -> str:
        """The command as a user would type it."""
        return shlex.join(["rl-inventory", *self.args])


def output_overrides(out_dir: str, run_id: str) -> list[str]:
    """``--set`` arguments that send every output of the steps under ``out_dir``."""
    sets = {
        "data.processed_dir": f"{out_dir}/processed",
        "demand.results_dir": f"{out_dir}/demand",
        "baselines.results_dir": f"{out_dir}/baselines",
        "baselines.calibrated_path": f"{out_dir}/calibrated.yaml",
        "training.run_dir": f"{out_dir}/training/{run_id}",
        "training.figures_dir": f"{out_dir}/figures",
        "sagemaker.results_dir": f"{out_dir}/training",
        "evaluation.results_dir": f"{out_dir}/eval",
    }
    return [arg for key, value in sets.items() for arg in ("--set", f"{key}={value}")]


def steps(
    config: str = DEFAULT_CONFIG, out_dir: str = DEFAULT_OUT_DIR, run_id: str = DEFAULT_RUN_ID
) -> list[Step]:
    """Every step of the local reproduction, in the order it runs."""
    common = ("--config", config, *output_overrides(out_dir, run_id))
    report = (
        "--set",
        f"report.template={TEMPLATE}",
        "--set",
        f"report.out_dir={out_dir}/report",
        "--set",
        f"report.run_id={run_id}",
        "--set",
        "report.aws_inputs=false",
    )
    model = f"{out_dir}/training/{run_id}/model"
    return [
        Step("data download", ("data", "download", *common)),
        Step("data prepare", ("data", "prepare", *common)),
        Step("data validate", ("data", "validate", *common)),
        Step("data sample", ("data", "sample", *common)),
        Step("decensor", ("decensor", *common)),
        Step("demand fit", ("demand", "fit", *common)),
        Step("demand gate-a", ("demand", "gate-a", *common)),
        Step("baselines calibrate-k", ("baselines", "calibrate-k", *common)),
        Step("baselines tune", ("baselines", "tune", *common)),
        Step("train", ("train", *common)),
        Step(
            "evaluate",
            ("evaluate", *common, "--model", model, "--run-id", run_id, "--stress"),
        ),
        Step("report build", ("report", "build", *common, *report)),
    ]


Runner = Callable[[Sequence[str]], int]


def _run(argv: Sequence[str]) -> int:
    return subprocess.run(list(argv), check=False).returncode  # noqa: S603  # nosec B603


def run(
    plan: Sequence[Step],
    *,
    dry_run: bool = False,
    runner: Runner | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> int:
    """Print each step and run it; return the first non-zero exit code, else 0.

    Args:
        plan: The steps, in order.
        dry_run: Only print the steps and their commands.
        runner: Runs one argv and returns its exit code; default: a subprocess.
        clock: Seconds, for the time each step took.
    """
    execute = runner or _run
    total = len(plan)
    for i, step in enumerate(plan, start=1):
        print(f"[{i}/{total}] {step.name}")
        print(f"    {step.display()}", flush=True)
        if dry_run:
            continue
        start = clock()
        code = execute([sys.executable, "-m", "rl_inventory.cli", *step.args])
        elapsed = clock() - start
        if code != 0:
            print(
                f"step {i}/{total} ({step.name}) failed with exit code {code} after {elapsed:.0f} s"
            )
            return code
        print(f"    done in {elapsed:.0f} s", flush=True)
    if dry_run:
        print(f"{total} steps (dry run: nothing was run)")
    else:
        print(f"all {total} steps passed")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse arguments, then list or run the steps."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="override YAML for every step")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="where every output goes")
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID, help="training and evaluation run")
    parser.add_argument("--from-step", default=None, help="start at this step (by name)")
    parser.add_argument("--dry-run", action="store_true", help="list the steps; run nothing")
    args = parser.parse_args(argv)
    plan = steps(args.config, args.out_dir, args.run_id)
    if args.from_step is not None:
        names = [s.name for s in plan]
        if args.from_step not in names:
            parser.error(f"--from-step must be one of: {', '.join(names)}")
        plan = plan[names.index(args.from_step) :]
    if not Path(args.config).is_file():
        parser.error(f"config not found: {args.config}")
    return run(plan, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
