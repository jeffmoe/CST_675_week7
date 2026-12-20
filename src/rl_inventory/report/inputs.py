"""Read every result the report quotes into one template context.

Nothing here computes a new result: the functions read the JSON and CSV files the other
commands wrote and summarise series (first, last, range, thirds) so the template can quote
them. A file that is missing is a :class:`~rl_inventory.report.render.ReportError` naming
the command that writes it.

Folders (all from the config):

- ``evaluation.results_dir/<run_id>/``: ``metrics.json``, ``gate_b.json``,
  ``hypotheses.json`` and ``figures/``;
- ``sagemaker.results_dir/<run_id>/``: ``model/`` (``config.yaml``, ``run_info.json``),
  ``output/`` (``reward_history.csv``, ``evaluations.csv``, ``best_state.json``,
  ``tensorboard/``, figures), ``cloudwatch_metrics.csv``, ``job_summary.json``;
- ``sagemaker.endpoint.results_dir/<run_id>/endpoint_eval.json``;
- ``demand.results_dir``, ``baselines.results_dir`` and the data sample's summary;
- with ``report.sweep_dir``: ``experiments.results_dir/<sweep>/comparison.json`` and the
  sweep jobs' ``job_summary.json``;
- with ``report.after_run_id``: the winner's ``metrics.json`` and ``gate_b.json``.
"""

from __future__ import annotations

import itertools
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from rl_inventory.aws.endpoint import EVAL_FILE
from rl_inventory.aws.monitor import FIGURE_FILE as CLOUDWATCH_FIGURE
from rl_inventory.aws.monitor import JOB_SUMMARY_FILE, METRICS_FILE
from rl_inventory.config import Config
from rl_inventory.data import schema
from rl_inventory.data.sample import sample_dir
from rl_inventory.demand.pipeline import DECENSOR_REPORT_FILE, FORECAST_METRICS_FILE, GATE_A_FILE
from rl_inventory.evaluation.pipeline import GATE_FILE, HYPOTHESES_FILE
from rl_inventory.evaluation.pipeline import METRICS_FILE as EVAL_METRICS_FILE
from rl_inventory.experiments.compare import COMPARISON_JSON, FIGURE_FILE, load_run
from rl_inventory.experiments.spec import load_sweep, sweep_name
from rl_inventory.policies.pipeline import CALIBRATION_FILE
from rl_inventory.report.render import ReportError
from rl_inventory.training.plots import COST_FILL_FIGURE, REWARD_FIGURE

logger = logging.getLogger(__name__)

TENSORBOARD_TAGS = (
    "train/approx_kl",
    "train/clip_fraction",
    "train/entropy_loss",
    "train/explained_variance",
    "train/value_loss",
    "train/learning_rate",
)
COST_PARTS = ("holding_cost", "lost_sales_cost", "ordering_cost")
NATS_PER_BIT = float(np.log(2.0))


def read_json(path: Path, made_by: str) -> Any:
    """Parse ``path``.

    Raises:
        ReportError: If it is missing, naming ``made_by``, the command that writes it.
    """
    if not path.is_file():
        msg = f"{path} not found; it is written by `{made_by}`"
        raise ReportError(msg)
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path, made_by: str) -> pd.DataFrame:
    """Read ``path`` as CSV.

    Raises:
        ReportError: If it is missing, naming ``made_by``.
    """
    if not path.is_file():
        msg = f"{path} not found; it is written by `{made_by}`"
        raise ReportError(msg)
    return pd.read_csv(path)


def series_summary(values: pd.Series) -> dict[str, float]:
    """First, last, min, max and the values at the quarter points of a series."""
    v = values.dropna().to_numpy(dtype=float)
    if v.size == 0:
        msg = "an empty series has no summary"
        raise ReportError(msg)
    at = [v[min(v.size - 1, round(q * (v.size - 1)))] for q in (0.25, 0.5, 0.75)]
    return {
        "n": int(v.size),
        "first": float(v[0]),
        "q25": float(at[0]),
        "q50": float(at[1]),
        "q75": float(at[2]),
        "last": float(v[-1]),
        "min": float(v.min()),
        "max": float(v.max()),
        "mean_last10": float(v[-10:].mean()),
    }


def history_summary(history: pd.DataFrame) -> dict[str, Any]:
    """Training episodes (``reward_history.csv``): counts, thirds and the cost split."""
    shocks = history["shock"].fillna("").astype(str) if "shock" in history else None
    bounds = np.linspace(0, len(history), 4).round().astype(int)
    thirds = [history.iloc[a:b] for a, b in itertools.pairwise(bounds)]
    total = float(history["total_cost"].sum())
    return {
        "episodes": len(history),
        "shock_episodes": 0 if shocks is None else int((shocks != "").sum()),
        "reward": series_summary(history["reward"]),
        "reward_thirds": [float(t["reward"].mean()) for t in thirds],
        "cost_thirds": [float(t["total_cost"].mean()) for t in thirds],
        "cost_share": {p: float(history[p].sum()) / total for p in COST_PARTS},
        "fill_rate_mean": float(history["fill_rate"].mean()),
        "fill_rate_min": float(history["fill_rate"].min()),
    }


def tensorboard_summary(folder: Path) -> dict[str, dict[str, float]]:
    """PPO update statistics from the run's TensorBoard events (``output/tensorboard``).

    Keys drop the ``train/`` prefix. The entropy is also given in bits
    (``entropy_bits``), from the negated ``entropy_loss`` in nats.

    Raises:
        ReportError: If there are no event files or a tag is missing.
    """
    from tensorboard.backend.event_processing.event_accumulator import (  # noqa: PLC0415
        EventAccumulator,
    )

    files = sorted(folder.rglob("events.out.tfevents.*"))
    if not files:
        msg = f"no TensorBoard events under {folder}; fetch the job's output first"
        raise ReportError(msg)
    acc = EventAccumulator(str(files[-1]), size_guidance={"scalars": 0})
    acc.Reload()
    tags = set(acc.Tags()["scalars"])
    out: dict[str, dict[str, float]] = {}
    for tag in TENSORBOARD_TAGS:
        if tag not in tags:
            msg = f"TensorBoard tag {tag} missing in {files[-1]}"
            raise ReportError(msg)
        values = pd.Series([e.value for e in acc.Scalars(tag)])
        out[tag.split("/", 1)[1]] = series_summary(values)
    bits = -pd.Series([e.value for e in acc.Scalars("train/entropy_loss")]) / NATS_PER_BIT
    out["entropy_bits"] = series_summary(bits)
    return out


def cloudwatch_summary(metrics: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Per CloudWatch metric (``cloudwatch_metrics.csv``): points, first, last and range."""
    out = {}
    for name, group in metrics.groupby("metric_name", sort=True):
        ordered = group.sort_values("timestamp")
        summary = series_summary(ordered["value"])
        summary["minutes"] = float(ordered["timestamp"].max()) / 60.0
        out[str(name)] = summary
    return out


def training_inputs(run_dir: Path, *, aws: bool = True) -> dict[str, Any]:
    """One training run: saved config, run info, validation and history.

    Args:
        run_dir: The run folder, with ``model/`` and ``output/``.
        aws: Also read the SageMaker files, ``cloudwatch_metrics.csv`` from
            ``aws monitor`` and ``job_summary.json`` from ``aws fetch``. Without them
            (a local run) ``cloudwatch`` and ``summary`` are None.
    """
    fetch = f"rl-inventory aws fetch --job {run_dir.name}"
    model, output = run_dir / "model", run_dir / "output"
    config_path = model / "config.yaml"
    if not config_path.is_file():
        msg = f"{config_path} not found; it is written by `{fetch}`"
        raise ReportError(msg)
    evaluations = read_csv(output / "evaluations.csv", fetch)
    history = read_csv(output / "reward_history.csv", fetch)
    cloudwatch, summary = None, None
    if aws:
        monitor = f"rl-inventory aws monitor --job {run_dir.name}"
        cloudwatch = cloudwatch_summary(read_csv(run_dir / METRICS_FILE, monitor))
        summary = read_json(run_dir / JOB_SUMMARY_FILE, fetch)
    return {
        "job": run_dir.name,
        "config": yaml.safe_load(config_path.read_text(encoding="utf-8")),
        "run_info": read_json(model / "run_info.json", fetch),
        "best": read_json(output / "best_state.json", fetch)["best"],
        "evaluations": evaluations.to_dict(orient="records"),
        "best_evaluation": int(evaluations.loc[evaluations["is_best"] == 1, "evaluation"].max()),
        "min_evaluation": evaluations.iloc[int(np.argmin(evaluations["total_cost"]))].to_dict(),
        "history": history_summary(history),
        "tensorboard": tensorboard_summary(output / "tensorboard"),
        "cloudwatch": cloudwatch,
        "summary": summary,
    }


def eval_inputs(eval_dir: Path) -> dict[str, Any]:
    """One evaluation: ``metrics.json``, ``gate_b.json`` and hypotheses by id."""
    made_by = f"rl-inventory evaluate --run-id {eval_dir.name} --stress"
    hypotheses = read_json(eval_dir / HYPOTHESES_FILE, made_by)
    if isinstance(hypotheses, Mapping):
        hypotheses = hypotheses.get("hypotheses", [])
    return {
        "run_id": eval_dir.name,
        "metrics": read_json(eval_dir / EVAL_METRICS_FILE, made_by),
        "gate": read_json(eval_dir / GATE_FILE, made_by),
        "hypotheses": {h["id"]: h for h in hypotheses},
    }


def sweep_inputs(config: Config, folder: Path, training_results: Path) -> dict[str, Any]:
    """The round-2 sweep: its experiment files, ``comparison.json`` and job costs."""
    experiments = config.require_experiments()
    name = sweep_name(folder)
    specs = load_sweep(folder, experiments.max_runs)
    out_dir = experiments.results_dir / name
    compare_cmd = f"rl-inventory experiments compare --dir {folder.as_posix()} --fetch"
    comparison = read_json(out_dir / COMPARISON_JSON, compare_cmd)
    jobs = [*comparison["runs"], comparison["reference"]]
    summaries = [
        read_json(training_results / j["job"] / JOB_SUMMARY_FILE, compare_cmd) for j in jobs
    ]
    curves = {
        j["job"]: load_run(training_results / j["job"], j["experiment"], j["job"]).evaluations
        for j in jobs
    }
    return {
        "name": name,
        "folder": folder.as_posix(),
        "specs": {
            s.name: {
                "description": s.description,
                "overrides": dict(s.overrides),
                "seeds": list(s.seeds),
                "total_timesteps": s.total_timesteps,
            }
            for s in specs
        },
        "comparison": comparison,
        "experiments": {e["experiment"]: e for e in comparison["experiments"]},
        "jobs": len(summaries),
        "instance_type": summaries[0]["instance_type"],
        "spot": all(s["spot"] for s in summaries),
        "training_seconds": sum(s["training_seconds"] or 0 for s in summaries),
        "billable_seconds": sum(s["billable_seconds"] or 0 for s in summaries),
        "longest_training_seconds": max(s["training_seconds"] or 0 for s in summaries),
        "evaluations_per_run": min(len(c) for c in curves.values()),
        "figure": out_dir / FIGURE_FILE,
    }


def figure_sources(
    eval_dir: Path,
    run_dir: Path,
    metrics: Mapping[str, Any],
    sweep: Mapping[str, Any] | None,
    *,
    aws: bool = True,
    after_dir: Path | None,
    after_metrics: Mapping[str, Any] | None,
) -> dict[str, Path]:
    """Figure id to source image; ids are ``eval/<stem>``, ``training/<stem>`` and so on."""
    figures = {f"eval/{Path(n).stem}": eval_dir / "figures" / n for n in metrics["figures"]}
    figures["training/reward_over_time"] = run_dir / "output" / "figures" / REWARD_FIGURE
    figures["training/cost_and_fill"] = run_dir / "output" / "figures" / COST_FILL_FIGURE
    if aws:
        figures["training/cloudwatch"] = run_dir / "figures" / CLOUDWATCH_FIGURE
    if sweep is not None:
        figures["sweep/reward_curves"] = Path(sweep["figure"])
    if after_dir is not None and after_metrics is not None:
        for n in after_metrics["figures"]:
            figures[f"after/{Path(n).stem}"] = after_dir / "figures" / n
    return figures


def load_inputs(config: Config) -> tuple[dict[str, Any], dict[str, Path]]:
    """The template context and figure sources for ``config.report``.

    Raises:
        ReportError: If any input file is missing.
    """
    report = config.require_report()
    sagemaker = config.require_sagemaker()
    eval_dir = config.evaluation.results_dir / report.run_id
    run_dir = sagemaker.results_dir / report.run_id
    evaluation = eval_inputs(eval_dir)
    training = training_inputs(run_dir, aws=report.aws_inputs)
    sample_path = sample_dir(config.data.processed_dir, config.data.sample.mode)
    demand = config.demand.results_dir
    context: dict[str, Any] = {
        "run_id": report.run_id,
        "max_entropy_bits": float(np.log2(training["config"]["env"]["max_days_of_cover"] + 1)),
        "m": evaluation["metrics"],
        "gate": evaluation["gate"],
        "hyp": evaluation["hypotheses"],
        "training": training,
        "endpoint": read_json(
            sagemaker.endpoint.results_dir / report.run_id / EVAL_FILE,
            f"rl-inventory aws deploy-eval --job {report.run_id}",
        )
        if report.aws_inputs
        else None,
        "demand": {
            "gate_a": read_json(demand / GATE_A_FILE, "rl-inventory demand gate-a"),
            "forecast": read_json(demand / FORECAST_METRICS_FILE, "rl-inventory demand fit"),
            "decensor": read_json(demand / DECENSOR_REPORT_FILE, "rl-inventory decensor"),
        },
        "calibration": read_json(
            config.baselines.results_dir / CALIBRATION_FILE, "rl-inventory baselines calibrate-k"
        ),
        "sample": read_json(sample_path / schema.SAMPLE_SUMMARY_FILE, "rl-inventory data sample"),
        "prepare": read_json(
            config.data.processed_dir / schema.SUMMARY_FILE, "rl-inventory data prepare"
        ),
        "sweep": None,
        "after": None,
    }
    if report.sweep_dir is not None:
        context["sweep"] = sweep_inputs(config, report.sweep_dir, sagemaker.results_dir)
    after_dir = None
    if report.after_run_id is not None:
        after_dir = config.evaluation.results_dir / report.after_run_id
        context["after"] = eval_inputs(after_dir)
    figures = figure_sources(
        eval_dir,
        run_dir,
        evaluation["metrics"],
        context["sweep"],
        aws=report.aws_inputs,
        after_dir=after_dir,
        after_metrics=None if context["after"] is None else context["after"]["metrics"],
    )
    logger.info("report inputs: %s, %s and %d figures", eval_dir, run_dir, len(figures))
    return context, figures
