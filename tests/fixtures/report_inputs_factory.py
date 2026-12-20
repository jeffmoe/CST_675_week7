"""A complete, small results tree for ``rl-inventory report build``.

Every file the report reads is written under one root: the evaluation (from the real
aggregation code, :mod:`fixtures.report_factory`), a fetched training job with TensorBoard
events and CloudWatch metrics, the endpoint check, the demand and baseline summaries, the
data sample summary and a six-experiment sweep with its ``comparison.json``. The paths are
returned as ``--set`` overrides, so the real template renders against fixture numbers.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import yaml

from fixtures import report_factory as rf
from rl_inventory.config import load_config

REPO = Path(__file__).resolve().parents[2]
RUN = "rl-inventory-ppo-20261219-000000"
SWEEP = "round2-short"
EXPERIMENTS = ("control", "ent-coef-0001", "excess-cover", "gamma-095", "lr-1e-3", "lr-constant")
OVERRIDES = {
    "control": {},
    "ent-coef-0001": {"training.ppo.ent_coef": 0.001},
    "excess-cover": {"reward.excess_cover_penalty": 0.002, "reward.excess_cover_days": 14.0},
    "gamma-095": {"rl.gamma": 0.95},
    "lr-1e-3": {"training.ppo.learning_rate": 0.001},
    "lr-constant": {"training.ppo.learning_rate_schedule": "constant"},
}
EVAL_FIGURES = (
    "action_histogram.png",
    "cost_by_policy.png",
    "cost_components_by_policy.png",
    "feature_importance.png",
    "fill_rate_by_store.png",
    "floor_tradeoff.png",
    "segment_heatmap.png",
    "snap_gap.png",
    "stress_results.png",
)
EXTRA_SCENARIOS = ("holding_rate=0.4", "base_lead_days=4", "smoothing_cap=none")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def write_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(2, 1))
    ax.plot([0, 1], [0, 1])
    fig.savefig(path, dpi=40)
    plt.close(fig)


def metrics() -> dict[str, Any]:
    """The synthetic evaluation, with the figures and scenarios the template quotes."""
    report = rf.report()
    report["figures"] = list(EVAL_FIGURES)
    for key in EXTRA_SCENARIOS:
        report["scenarios"][key] = copy.deepcopy(report["scenarios"]["holding_rate=0.15"])
    return report


def write_tensorboard(folder: Path) -> None:
    from torch.utils.tensorboard import SummaryWriter

    writer = SummaryWriter(str(folder))
    for step in range(5):
        decay = 1.0 - step / 5
        writer.add_scalar("train/approx_kl", 0.01 * decay, step)
        writer.add_scalar("train/clip_fraction", 0.08 * decay, step)
        writer.add_scalar("train/entropy_loss", -3.0 + 0.05 * step, step)
        writer.add_scalar("train/explained_variance", 0.1 + 0.2 * step, step)
        writer.add_scalar("train/value_loss", 0.6 - 0.1 * step, step)
        writer.add_scalar("train/learning_rate", 3e-4 * decay, step)
    writer.close()


def write_job_outputs(run_dir: Path, *, costs: tuple[float, ...], fill: float) -> None:
    """``output/`` with validation and history, and ``job_summary.json``."""
    out = run_dir / "output"
    out.mkdir(parents=True, exist_ok=True)
    steps = [2_000_000 * (i + 1) for i in range(len(costs))]
    best = min(range(len(costs)), key=lambda i: costs[i])
    pd.DataFrame(
        {
            "timestep": steps,
            "evaluation": range(1, len(costs) + 1),
            "total_cost": costs,
            "fill_rate": fill,
            "worst_store_fill_rate": fill - 0.001,
            "floor_breaches": 10.0,
            "is_best": [int(i <= best) for i in range(len(costs))],
        }
    ).to_csv(out / "evaluations.csv", index=False)
    best_row = {
        "total_cost": costs[best],
        "fill_rate": fill,
        "worst_store_fill_rate": fill - 0.001,
        "floor_breaches": 10.0,
    }
    write_json(out / "best_state.json", {"best": best_row, "n_evaluations": len(costs)})
    n = 9
    pd.DataFrame(
        {
            "timestep": [100_000 * (i + 1) for i in range(n)],
            "episode": range(1, n + 1),
            "world": [i % 2 for i in range(n)],
            "reward": [-7.0 + 0.3 * i for i in range(n)],
            "total_cost": [5000.0 - 100 * i for i in range(n)],
            "holding_cost": [3000.0] * n,
            "lost_sales_cost": [1500.0 - 100 * i for i in range(n)],
            "ordering_cost": [500.0] * n,
            "fill_rate": [0.99] * n,
            "worst_store_fill_rate": [0.98] * n,
            "floor_breaches": [0] * n,
            "orders_per_pair_week": [2.0] * n,
            "shock": ["", "jump", "", "", "drop", "", "", "", ""],
        }
    ).to_csv(out / "reward_history.csv", index=False)
    write_json(
        run_dir / "job_summary.json",
        {
            "name": run_dir.name,
            "status": "Completed",
            "instance_type": "ml.c5.xlarge",
            "spot": True,
            "training_seconds": 600,
            "billable_seconds": 220,
        },
    )


def write_training(run_dir: Path) -> None:
    """The evaluated job: saved config, run info, outputs, TensorBoard and CloudWatch."""
    config = load_config(REPO / "configs" / "ppo.yaml", [])
    model = run_dir / "model"
    model.mkdir(parents=True)
    saved = config.model_dump(mode="json", exclude={"reward", "experiments", "report"})
    (model / "config.yaml").write_text(yaml.safe_dump(saved), encoding="utf-8")
    write_json(
        model / "run_info.json",
        {"num_envs": 2560, "num_timesteps": 20_152_320, "resumed_from": None},
    )
    write_job_outputs(run_dir, costs=(22000.0, 19000.0, 19500.0), fill=0.998)
    write_tensorboard(run_dir / "output" / "tensorboard" / "ppo_1")
    pd.DataFrame(
        {
            "timestamp": [0.0, 60.0, 120.0, 0.0, 60.0],
            "metric_name": ["train:reward"] * 3 + ["validation:cost"] * 2,
            "value": [-7.0, -6.0, -5.5, 22000.0, 19000.0],
        }
    ).to_csv(run_dir / "cloudwatch_metrics.csv", index=False)
    for name in ("reward_over_time.png", "cost_and_fill_over_time.png"):
        write_png(run_dir / "output" / "figures" / name)
    write_png(run_dir / "figures" / "reward_cloudwatch_vs_history.png")


def write_sweep(root: Path, training: Path, experiments: Path) -> Path:
    """Six experiment files, their fetched jobs and ``comparison.json``; returns the folder."""
    folder = root / "configs" / "experiments" / SWEEP
    folder.mkdir(parents=True)
    runs = []
    for i, name in enumerate(EXPERIMENTS):
        spec = {
            "name": name,
            "description": f"fixture experiment {name}",
            "base_config": str(REPO / "configs" / "ppo.yaml"),
            "seeds": [20261209],
            "total_timesteps": 6_000_000,
            "overrides": OVERRIDES[name],
        }
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
        job = f"rl-inventory-{SWEEP}-{name}-s1-20261220-000000"
        cost = 20000.0 - 200.0 * i
        write_job_outputs(training / job, costs=(22000.0, cost), fill=0.998 - 0.0005 * i)
        runs.append(
            {
                "experiment": name,
                "seed": 20261209,
                "job": job,
                "cost": cost,
                "fill_rate": 0.998 - 0.0005 * i,
                "worst_fill_rate": 0.997,
                "floor_breaches": 10.0 + i,
                "final_cost": cost,
            }
        )
    control, rest = runs[0], runs[1:]
    summaries = [
        {
            "experiment": r["experiment"],
            "n_seeds": 1,
            "cost": r["cost"],
            "cost_sd": None,
            "fill_rate": r["fill_rate"],
            "worst_fill_rate": r["worst_fill_rate"],
            "floor_breaches": r["floor_breaches"],
            "saving_pct": 100 * (control["cost"] - r["cost"]) / control["cost"],
            "qualifies": False,
        }
        for r in rest
    ]
    out = experiments / SWEEP
    write_json(
        out / "comparison.json",
        {
            "sweep": SWEEP,
            "fill_tolerance": 0.0,
            "reference": control,
            "experiments": summaries,
            "runs": rest,
            "winner": None,
        },
    )
    write_png(out / "reward_curves.png")
    return folder


def build_tree(root: Path) -> list[str]:
    """Write every report input under ``root``; returns the ``--set`` overrides to use it."""
    results = root / "results"
    training, experiments = results / "training", results / "experiments"
    eval_dir = results / "eval" / RUN
    report = metrics()
    write_json(eval_dir / "metrics.json", report)
    write_json(eval_dir / "gate_b.json", report["gate"])
    write_json(eval_dir / "hypotheses.json", report["hypotheses"])
    for name in EVAL_FIGURES:
        write_png(eval_dir / "figures" / name)
    write_training(training / RUN)
    write_json(
        results / "endpoint" / RUN / "endpoint_eval.json",
        {
            "endpoint": "rl-inventory-policy-x",
            "records": 200,
            "requests": 4,
            "errors": 0,
            "mismatches": 0,
            "parity": True,
            "latency_ms_p50": 100.0,
            "latency_ms_p95": 500.0,
            "fallback_records": 3,
            "instance_type": "ml.m5.large",
            "batch_size": 50,
            "endpoint_lifetime_seconds": 480.0,
            "deleted": True,
        },
    )
    demand = results / "demand"
    write_json(
        demand / "gate_a.json",
        {
            "passed": True,
            "checks": {
                "weekly_mape": {"value": 0.04, "threshold": 0.15, "evaluated": True},
                "daily_ks": {"value": 0.009, "threshold": 0.1, "evaluated": True},
                "snap_uplift": {"value": 0.008, "threshold": 0.05, "evaluated": True},
            },
        },
    )
    write_json(
        demand / "forecast_metrics.json",
        {
            "interval_nominal": 0.8,
            "model": {"mae": 1.06, "interval_coverage": 0.93},
            "seasonal_naive": {"mae": 1.35},
        },
    )
    write_json(
        demand / "decensor_report.json",
        {
            "series": 1800,
            "p_threshold": 0.01,
            "totals": {
                "share_flagged": 0.22,
                "units_added_share_of_sales": 0.21,
                "intermittent_series": 1271,
            },
        },
    )
    write_json(
        results / "baselines" / "calibration.json",
        {"fixed_order_cost": 0.01, "orders_per_week": 1.72, "target": 2.0, "converged": False},
    )
    processed = root / "data" / "processed"
    write_json(processed / "prepare_summary.json", {"total_rows": 46_881_677})
    write_json(
        processed / "samples" / "sample" / "sample_summary.json",
        {
            "n_items": 180,
            "n_stores": 10,
            "n_series": 1800,
            "items_per_stratum": 20,
            "strata": {f"S{i}": 20 for i in range(9)},
            "min_on_sale_days": 1095,
        },
    )
    folder = write_sweep(root, training, experiments)
    return [
        f"evaluation.results_dir={(results / 'eval').as_posix()}",
        f"sagemaker.results_dir={training.as_posix()}",
        f"sagemaker.endpoint.results_dir={(results / 'endpoint').as_posix()}",
        f"experiments.results_dir={experiments.as_posix()}",
        f"demand.results_dir={demand.as_posix()}",
        f"baselines.results_dir={(results / 'baselines').as_posix()}",
        f"data.processed_dir={processed.as_posix()}",
        "data.sample.mode=sample",
        f"report.template={(REPO / 'docs' / 'report' / 'report.md.j2').as_posix()}",
        f"report.out_dir={(root / 'docs' / 'report').as_posix()}",
        f"report.run_id={RUN}",
        f"report.sweep_dir={folder.as_posix()}",
    ]
