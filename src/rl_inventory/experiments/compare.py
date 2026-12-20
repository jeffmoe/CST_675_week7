"""Compare a sweep's runs and pick the winner (``rl-inventory experiments compare``).

Model selection reads only training outputs: each job's ``evaluations.csv`` and
``best_state.json``, which hold the deterministic policy's results on the validation
slice at the end of the *training* window (``training.evaluation.validation_days``).
The holdout year is never read to choose. A run is judged by its best validation model,
the one ``best_model.zip`` holds and ``evaluate`` would load.

An experiment is the mean over its seeds. It wins when its mean validation cost is
below the reference run's (the current best job) at a mean validation fill rate no
lower than the reference's minus ``training.evaluation.fill_rate_tolerance``; among
several, the cheapest wins. If none qualifies, the reference stays.

After the winner is evaluated on the holdout year, :func:`holdout_rows` and
:func:`gate_rows` read the two evaluation folders for the before-vs-after table. They
are only called with folders passed explicitly, after selection.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from rl_inventory.experiments.spec import ExperimentError, sweep_name
from rl_inventory.experiments.sweep import manifest_path, read_manifest
from rl_inventory.figure_style import CATEGORICAL, DPI, INK, style_axes

logger = logging.getLogger(__name__)

OUTPUT_DIR = "output"
EVALUATIONS_FILE = "evaluations.csv"
BEST_STATE_FILE = "best_state.json"
HISTORY_FILE = "reward_history.csv"
COMPARISON_FILE = "comparison.md"
COMPARISON_JSON = "comparison.json"
FIGURE_FILE = "reward_curves.png"
REFERENCE = "reference"
HOLDOUT_METRICS = (
    ("total_cost", "Total cost", 1),
    ("fill_rate", "Fill rate", 4),
    ("worst_store_fill_rate", "Worst-store fill rate", 4),
    ("floor_breaches", "Floor breaches", 1),
)


@dataclasses.dataclass(frozen=True)
class RunValidation:
    """One training job's results on the validation slice (training window only).

    Attributes:
        experiment: Experiment name (``reference`` for the current best job).
        seed: Training seed, or None when unknown.
        job: SageMaker job name.
        cost, fill_rate, worst_fill_rate, floor_breaches: Of the best validation model.
        final_cost: Validation cost of the last evaluation.
        evaluations: Validation history: ``timestep`` and ``total_cost``.
        history: Training episodes: ``timestep`` and ``reward``.
    """

    experiment: str
    seed: int | None
    job: str
    cost: float
    fill_rate: float
    worst_fill_rate: float
    floor_breaches: float
    final_cost: float
    evaluations: pd.DataFrame
    history: pd.DataFrame


@dataclasses.dataclass(frozen=True)
class ExperimentSummary:
    """An experiment's validation results, averaged over its seeds."""

    experiment: str
    n_seeds: int
    cost: float
    cost_sd: float
    fill_rate: float
    worst_fill_rate: float
    floor_breaches: float
    saving_pct: float
    """Saving against the reference's validation cost, percent (positive = cheaper)."""
    qualifies: bool
    """Fill rate within tolerance of the reference, and every seed finished."""


def load_run(run_dir: Path, experiment: str, job: str, seed: int | None = None) -> RunValidation:
    """Read one job's validation results from ``<run_dir>/output/``.

    Raises:
        ExperimentError: If the job's outputs have not been fetched.
    """
    out = run_dir / OUTPUT_DIR
    paths = [out / BEST_STATE_FILE, out / EVALUATIONS_FILE, out / HISTORY_FILE]
    missing = [p for p in paths if not p.is_file()]
    if missing:
        msg = (
            f"{job}: {', '.join(p.name for p in missing)} not found in {out}; "
            f"run `rl-inventory aws fetch --job {job}` (or compare --fetch)"
        )
        raise ExperimentError(msg)
    best = json.loads(paths[0].read_text(encoding="utf-8"))["best"]
    evaluations = pd.read_csv(paths[1])
    history = pd.read_csv(paths[2], usecols=["timestep", "reward"])
    return RunValidation(
        experiment=experiment,
        seed=seed,
        job=job,
        cost=float(best["total_cost"]),
        fill_rate=float(best["fill_rate"]),
        worst_fill_rate=float(best["worst_store_fill_rate"]),
        floor_breaches=float(best["floor_breaches"]),
        final_cost=float(evaluations["total_cost"].iloc[-1]),
        evaluations=evaluations[["timestep", "total_cost"]],
        history=history,
    )


def load_manifest_runs(manifest: Mapping[str, Any], results_dir: Path) -> list[RunValidation]:
    """Every job in a sweep manifest, read from ``<results_dir>/<job>/``."""
    return [
        load_run(results_dir / j["job_name"], j["experiment"], j["job_name"], j.get("seed"))
        for j in manifest["jobs"]
    ]


def summarize(
    runs: Sequence[RunValidation],
    reference: RunValidation,
    *,
    fill_tolerance: float,
    expected_seeds: int | None = None,
) -> list[ExperimentSummary]:
    """One summary per experiment (name order), from validation results only.

    Args:
        runs: The sweep's runs.
        reference: The current best job.
        fill_tolerance: ``training.evaluation.fill_rate_tolerance``.
        expected_seeds: Seeds per experiment; an experiment with fewer runs does not
            qualify. None skips the check.
    """
    out: list[ExperimentSummary] = []
    for name in sorted({r.experiment for r in runs}):
        group = [r for r in runs if r.experiment == name]
        costs = np.array([r.cost for r in group])
        fill = float(np.mean([r.fill_rate for r in group]))
        cost = float(costs.mean())
        complete = expected_seeds is None or len(group) >= expected_seeds
        out.append(
            ExperimentSummary(
                experiment=name,
                n_seeds=len(group),
                cost=cost,
                cost_sd=float(costs.std(ddof=1)) if len(group) > 1 else math.nan,
                fill_rate=fill,
                worst_fill_rate=float(np.mean([r.worst_fill_rate for r in group])),
                floor_breaches=float(np.mean([r.floor_breaches for r in group])),
                saving_pct=100.0 * (reference.cost - cost) / reference.cost,
                qualifies=complete and fill >= reference.fill_rate - fill_tolerance,
            )
        )
    return out


def select_winner(
    summaries: Sequence[ExperimentSummary], reference: RunValidation
) -> ExperimentSummary | None:
    """The cheapest qualifying experiment that beats the reference's validation cost.

    Only validation results enter: the arguments hold no holdout numbers. Ties go to
    the first name. Returns None when nothing beats the reference.
    """
    better = [s for s in summaries if s.qualifies and s.cost < reference.cost]
    if not better:
        return None
    return min(better, key=lambda s: (s.cost, s.experiment))


# --- figure -------------------------------------------------------------------------------


def _mean_curve(frames: Sequence[pd.DataFrame], column: str, window: int) -> pd.Series:
    """Mean over runs of a per-run rolling mean, indexed by timestep (rounded per run)."""
    curves = []
    for frame in frames:
        by_step = frame.groupby("timestep")[column].mean().sort_index()
        curves.append(by_step.rolling(window, min_periods=1).mean().reset_index(drop=True))
    steps = frames[0].groupby("timestep")[column].mean().sort_index().index
    table = pd.concat(curves, axis=1)
    mean: pd.Series = table.mean(axis=1).iloc[: len(steps)]
    mean.index = steps[: len(mean)]
    return mean


def plot_curves(
    runs: Sequence[RunValidation], reference: RunValidation, out: Path, *, window: int
) -> Path:
    """Overlaid curves per experiment (seed mean) and the reference.

    Left: training episode reward (rolling mean of ``window`` episodes); a run with a
    reward refinement shows its shaped reward. Right: raw validation cost, the measure
    the winner is picked on.
    """
    names = sorted({r.experiment for r in runs})
    fig = Figure(figsize=(11, 4.2), dpi=DPI)
    reward_ax, cost_ax = fig.subplots(1, 2)
    series = [(n, [r for r in runs if r.experiment == n]) for n in names]
    for i, (name, group) in enumerate([*series, (REFERENCE, [reference])]):
        is_ref = name == REFERENCE
        color = INK if is_ref else CATEGORICAL[i % len(CATEGORICAL)]
        style = {"color": color, "linewidth": 2.0, "linestyle": "--" if is_ref else "-"}
        label = f"{name} (current best)" if is_ref else f"{name} ({len(group)} seeds)"
        reward = _mean_curve([r.history for r in group], "reward", window)
        reward_ax.plot(reward.index / 1e6, reward.to_numpy(), label=label, **style)
        cost = _mean_curve([r.evaluations for r in group], "total_cost", 1)
        cost_ax.plot(cost.index / 1e6, cost.to_numpy(), marker="o", markersize=4, **style)
    reward_ax.set_title("Training episode reward (rolling mean)", loc="left", fontsize=10)
    reward_ax.set_xlabel("Timesteps (millions)")
    reward_ax.set_ylabel("Reward per episode")
    cost_ax.set_title("Validation cost, training window (raw)", loc="left", fontsize=10)
    cost_ax.set_xlabel("Timesteps (millions)")
    cost_ax.set_ylabel("Total cost")
    for ax in (reward_ax, cost_ax):
        style_axes(ax)
    fig.legend(loc="lower center", ncol=min(len(names) + 1, 4), frameon=False, fontsize=8)
    fig.subplots_adjust(bottom=0.27, wspace=0.25)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    logger.info("wrote %s", out)
    return out


# --- holdout (final check only) ------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        msg = f"{path} not found; run `rl-inventory evaluate ... --stress` first"
        raise ExperimentError(msg)
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


def holdout_rows(before_dir: Path, after_dir: Path, policy: str = "ppo") -> list[list[str]]:
    """Base-case holdout metrics of ``policy`` before and after (``metrics.json``).

    Called only for the final check, after the winner was chosen on validation.
    """
    before = _read_json(before_dir / "metrics.json")["scenarios"]["base"]["policies"][policy]
    after = _read_json(after_dir / "metrics.json")["scenarios"]["base"]["policies"][policy]
    rows = []
    for key, label, digits in HOLDOUT_METRICS:
        b, a = float(before[key]["mean"]), float(after[key]["mean"])
        rows.append([label, f"{b:,.{digits}f}", f"{a:,.{digits}f}", f"{a - b:+,.{digits}f}"])
    return rows


def gate_rows(before_dir: Path, after_dir: Path) -> list[list[str]]:
    """Gate B verdict per segment before and after (``gate_b.json``), overall last."""
    before = _read_json(before_dir / "gate_b.json")
    after = _read_json(after_dir / "gate_b.json")
    segments = sorted(set(before["segments"]) | set(after["segments"]))
    rows = []
    for seg in segments:
        b = before["segments"].get(seg, {})
        a = after["segments"].get(seg, {})
        rows.append(
            [
                seg,
                f"{b.get('verdict', '-')} ({b.get('chosen_policy', '-')})",
                f"{a.get('verdict', '-')} ({a.get('chosen_policy', '-')})",
            ]
        )
    rows.append(["**overall**", str(before["overall"]), str(after["overall"])])
    return rows


# --- report ---------------------------------------------------------------------------------


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return lines


def _fmt(value: float, digits: int) -> str:
    return "-" if math.isnan(value) else f"{value:,.{digits}f}"


def validation_rows(
    summaries: Sequence[ExperimentSummary], reference: RunValidation
) -> list[list[str]]:
    """The validation table: the reference first, then every experiment."""
    rows = [
        [
            f"{REFERENCE} (`{reference.job}`)",
            "1",
            _fmt(reference.cost, 1),
            "-",
            _fmt(reference.fill_rate, 4),
            _fmt(reference.worst_fill_rate, 4),
            _fmt(reference.floor_breaches, 1),
            "0.0",
            "-",
        ]
    ]
    for s in summaries:
        rows.append(
            [
                s.experiment,
                str(s.n_seeds),
                _fmt(s.cost, 1),
                _fmt(s.cost_sd, 1),
                _fmt(s.fill_rate, 4),
                _fmt(s.worst_fill_rate, 4),
                _fmt(s.floor_breaches, 1),
                f"{s.saving_pct:+.1f}",
                "yes" if s.qualifies else "no",
            ]
        )
    return rows


def run_rows(runs: Sequence[RunValidation]) -> list[list[str]]:
    """One row per job."""
    return [
        [
            r.experiment,
            "-" if r.seed is None else str(r.seed),
            f"`{r.job}`",
            _fmt(r.cost, 1),
            _fmt(r.final_cost, 1),
            _fmt(r.fill_rate, 4),
            _fmt(r.floor_breaches, 0),
        ]
        for r in sorted(runs, key=lambda r: (r.experiment, r.seed or 0))
    ]


def comparison_markdown(
    sweep: str,
    summaries: Sequence[ExperimentSummary],
    runs: Sequence[RunValidation],
    reference: RunValidation,
    winner: ExperimentSummary | None,
    *,
    fill_tolerance: float,
    holdout: tuple[list[list[str]], list[list[str]], str, str] | None = None,
) -> str:
    """The comparison file's text."""
    lines = [
        f"# Sweep {sweep}: comparison",
        "",
        "Generated by `rl-inventory experiments compare`. Every number in the first two "
        "tables is from the validation slice at the end of the training window; the "
        "holdout year was not read to pick the winner.",
        "",
        "## Validation (training window)",
        "",
        "Mean over seeds of each run's best validation model. Saving is against the "
        "reference's validation cost (positive = cheaper). An experiment qualifies when "
        "every seed finished and its mean fill rate is at least the reference's "
        f"minus {fill_tolerance:g}.",
        "",
        *_table(
            [
                "Experiment",
                "Seeds",
                "Cost",
                "Cost SD",
                "Fill rate",
                "Worst-store fill",
                "Floor breaches",
                "Saving %",
                "Qualifies",
            ],
            validation_rows(summaries, reference),
        ),
        "",
        "## Winner",
        "",
    ]
    if winner is None:
        lines.append(
            "No experiment beats the current best on validation cost at an equal or higher "
            f"fill rate. The current best (`{reference.job}`) stays."
        )
    else:
        lines.append(
            f"**{winner.experiment}**: validation cost {winner.cost:,.1f} against "
            f"{reference.cost:,.1f} ({winner.saving_pct:+.1f}%), fill rate "
            f"{winner.fill_rate:.4f} against {reference.fill_rate:.4f}."
        )
    lines += [
        "",
        f"![Reward and validation cost per experiment]({FIGURE_FILE})",
        "",
        "## Runs",
        "",
        *_table(
            ["Experiment", "Seed", "Job", "Best cost", "Final cost", "Fill rate", "Breaches"],
            run_rows(runs),
        ),
        "",
    ]
    if holdout is not None:
        metric_rows, segment_rows, before_id, after_id = holdout
        lines += [
            "## Final check: holdout year (winner only)",
            "",
            f"Base case of `rl-inventory evaluate --stress`: before = `{before_id}`, after = "
            f"`{after_id}`. PPO's mean over replications.",
            "",
            *_table(["Metric", "Before", "After", "Change"], metric_rows),
            "",
            "Gate B by segment (verdict and the Hybrid's policy):",
            "",
            *_table(["Segment", "Before", "After"], segment_rows),
            "",
        ]
    return "\n".join(lines)


def write_comparison(path: Path, text: str) -> Path:
    """Write the comparison file (LF line endings)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    logger.info("wrote %s", path)
    return path


def _finite(value: float) -> float | None:
    return None if math.isnan(value) else value


def _run_record(run: RunValidation) -> dict[str, Any]:
    return {
        "experiment": run.experiment,
        "seed": run.seed,
        "job": run.job,
        "cost": run.cost,
        "fill_rate": run.fill_rate,
        "worst_fill_rate": run.worst_fill_rate,
        "floor_breaches": run.floor_breaches,
        "final_cost": run.final_cost,
    }


def comparison_record(
    name: str,
    summaries: Sequence[ExperimentSummary],
    runs: Sequence[RunValidation],
    reference: RunValidation,
    winner: ExperimentSummary | None,
    *,
    fill_tolerance: float,
) -> dict[str, Any]:
    """The comparison as JSON-ready data (``comparison.json``), validation results only.

    A standard deviation that is undefined (one seed) is null.
    """
    return {
        "sweep": name,
        "fill_tolerance": fill_tolerance,
        "reference": _run_record(reference),
        "experiments": [
            {**dataclasses.asdict(s), "cost_sd": _finite(s.cost_sd)} for s in summaries
        ],
        "runs": [_run_record(r) for r in runs],
        "winner": None if winner is None else winner.experiment,
    }


# --- command ----------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CompareArgs:
    """Options of ``rl-inventory experiments compare``."""

    folder: Path
    reference_job: str
    before_eval: Path | None = None
    after_eval: Path | None = None


@dataclasses.dataclass(frozen=True)
class CompareResult:
    """What ``compare`` found and wrote."""

    summaries: list[ExperimentSummary]
    winner: ExperimentSummary | None
    comparison: Path
    figure: Path


def compare(
    args: CompareArgs,
    *,
    training_results: Path,
    experiments_results: Path,
    fill_tolerance: float,
    window: int,
    expected_seeds: int | None = None,
    fetch: Any = None,
) -> CompareResult:
    """Build ``<experiments_results>/<sweep>/comparison.md`` and the curve figure.

    Args:
        args: Folder, reference job and, for the final check, the two evaluation folders.
        training_results: Where fetched jobs live (``sagemaker.results_dir``).
        experiments_results: ``experiments.results_dir``.
        fill_tolerance: ``training.evaluation.fill_rate_tolerance``.
        window: Episodes in the reward curve's rolling mean.
        expected_seeds: Seeds per experiment.
        fetch: Called with a job name when its outputs are missing; None to fail instead.

    Raises:
        ExperimentError: If the manifest or a job's outputs are missing, or only one of the
            two evaluation folders is given.
    """
    if (args.before_eval is None) != (args.after_eval is None):
        msg = "give both --before-eval and --after-eval, or neither"
        raise ExperimentError(msg)
    name = sweep_name(args.folder)
    path = manifest_path(experiments_results, name)
    manifest = read_manifest(path)
    if not manifest["jobs"]:
        msg = f"no jobs recorded in {path}; run `rl-inventory aws sweep --dir {args.folder}`"
        raise ExperimentError(msg)
    jobs = [str(j["job_name"]) for j in manifest["jobs"]] + [args.reference_job]
    for job in jobs:
        if (
            fetch is not None
            and not (training_results / job / OUTPUT_DIR / BEST_STATE_FILE).is_file()
        ):
            fetch(job)
    runs = [
        r for r in load_manifest_runs(manifest, training_results) if r.job != args.reference_job
    ]
    reference = load_run(training_results / args.reference_job, REFERENCE, args.reference_job)
    summaries = summarize(
        runs, reference, fill_tolerance=fill_tolerance, expected_seeds=expected_seeds
    )
    winner = select_winner(summaries, reference)
    out_dir = experiments_results / name
    figure = plot_curves(runs, reference, out_dir / FIGURE_FILE, window=window)
    holdout = None
    if args.before_eval is not None and args.after_eval is not None:
        holdout = (
            holdout_rows(args.before_eval, args.after_eval),
            gate_rows(args.before_eval, args.after_eval),
            args.before_eval.name,
            args.after_eval.name,
        )
    text = comparison_markdown(
        name, summaries, runs, reference, winner, fill_tolerance=fill_tolerance, holdout=holdout
    )
    comparison = write_comparison(out_dir / COMPARISON_FILE, text)
    record = comparison_record(
        name, summaries, runs, reference, winner, fill_tolerance=fill_tolerance
    )
    write_comparison(out_dir / COMPARISON_JSON, json.dumps(record, indent=2) + "\n")
    if winner is None:
        logger.info("no experiment beats %s on validation; the current best stays", reference.job)
    else:
        logger.info("winner: %s (validation saving %+.1f%%)", winner.experiment, winner.saving_pct)
    return CompareResult(summaries, winner, comparison, figure)
