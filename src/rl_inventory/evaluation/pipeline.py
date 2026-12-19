"""``rl-inventory evaluate``: the holdout evaluation end to end (plan 4.3 to 4.5, 7, 8).

This is the only code that reads the holdout year. Nothing here tunes anything on it:
the baselines come from the training-window tuning cache (``baselines tune``), PPO from
training, and the detector settings from the config. The Hybrid policy *selects* PPO or
a baseline per segment from the Gate B result on the holdout, as the plan prescribes;
its holdout numbers are therefore optimistic and the summary says so.

Writes ``<evaluation.results_dir>/<run_id>/``:

* ``metrics.json``: every scenario, policy and metric with its interval, paired
  differences against the best baseline, diagnostics and the inputs of the gate;
* ``replications.csv``: one row per scenario, policy and replication;
* ``gate_b.json`` and ``hybrid_policy.csv`` (segment -> chosen policy);
* ``hypotheses.json``, ``feature_importance.csv``, ``summary.md``;
* ``figures/*.png``.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import pickle  # nosec B403 - loads this project's own VecNormalize statistics
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.base_class import BaseAlgorithm

from rl_inventory.config import Config
from rl_inventory.data.sample import assign_segments, segment_thresholds
from rl_inventory.demand.pipeline import DEMAND_PATHS_FILE
from rl_inventory.env.observation import FeatureSpec, build_feature_spec
from rl_inventory.env.panel import PairPanel, panel_from_paths
from rl_inventory.evaluation import figures
from rl_inventory.evaluation.explain import permutation_importance
from rl_inventory.evaluation.gate import GateResult, gate_b
from rl_inventory.evaluation.hypotheses import Hypothesis, h1, h2, h3, h4, h5, not_evaluated
from rl_inventory.evaluation.metrics import Interval, paired_differences
from rl_inventory.evaluation.runner import (
    GUARDED,
    HYBRID,
    LEARNED,
    EvaluationError,
    ModelPolicy,
    PolicyFactory,
    Runs,
    ScenarioSummary,
    StateSample,
    aggregate,
    best_policy,
    fixed,
    guarded,
    holdout_window,
    hybrid,
    pair_segments,
    run_scenario,
    segment_table,
)
from rl_inventory.evaluation.runner import PPO as PPO_NAME
from rl_inventory.evaluation.stress import BASE, Scenario, scenario_plan
from rl_inventory.evaluation.summary import write_summary
from rl_inventory.policies.pipeline import build_policy
from rl_inventory.policies.tuning import TuningError, resolve_fixed_order_cost
from rl_inventory.training.plots import PlotError, find_history, plot_reward_history

logger = logging.getLogger(__name__)

RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")
GATE_EXCLUDED_GROUPS = (BASE, "floor")
METRICS_FILE = "metrics.json"
GATE_FILE = "gate_b.json"
HYBRID_FILE = "hybrid_policy.csv"
HYPOTHESES_FILE = "hypotheses.json"
IMPORTANCE_FILE = "feature_importance.csv"
REPLICATIONS_FILE = "replications.csv"
IMPORTANCE_COLUMNS = ("feature", "mean_abs_change", "std_abs_change", "share_changed")


# --- inputs -----------------------------------------------------------------------------


def read_segments(frame: pd.DataFrame, panel: PairPanel, config: Config) -> npt.NDArray[np.str_]:
    """Velocity segment of each pair: the demand paths' ``segment``, else from ``mu``.

    Without a ``segment`` column (synthetic paths), items are split by their mean ``mu``
    across stores, with ``data.sample.velocity_thresholds`` or terciles.
    """
    if "segment" in frame.columns:
        seg = frame.drop_duplicates(["store_id", "item_id"]).set_index(["store_id", "item_id"])
        keys = pd.MultiIndex.from_arrays([panel.store_id, panel.item_id])
        values = seg["segment"].astype(str).reindex(keys)
        if values.isna().any():
            msg = "some pairs have no velocity segment in the demand paths"
            raise EvaluationError(msg)
        found: npt.NDArray[np.str_] = values.to_numpy(dtype=str)
        return found
    velocity = pd.Series(panel.mu).groupby(panel.item_id).mean()
    thresholds = segment_thresholds(velocity, config.data.sample.velocity_thresholds)
    labels = assign_segments(velocity, thresholds).astype(str)
    return labels.reindex(panel.item_id).to_numpy(dtype=str)


def load_inputs(config: Config) -> tuple[PairPanel, npt.NDArray[np.str_]]:
    """Panel of every pair and its velocity segment.

    Raises:
        EvaluationError: If the demand paths are missing.
    """
    path = config.data.processed_dir / DEMAND_PATHS_FILE
    if not path.is_file():
        msg = f"{path} not found; run `rl-inventory demand fit` or set data.processed_dir"
        raise EvaluationError(msg)
    frame = pd.read_parquet(path)
    split = config.data.split
    panel = panel_from_paths(frame, split.train_start, split.train_end)
    return panel, read_segments(frame, panel, config)


@dataclass(frozen=True)
class ModelBundle:
    """A trained model and what it needs to act.

    Attributes:
        model: The SB3 model.
        normalizer: Its observation statistics (VecNormalize), or None.
        algo: ``ppo`` or ``dqn``.
        model_file, stats_file: The files read.
        model_dir: Their folder.
    """

    model: BaseAlgorithm
    normalizer: Any
    algo: str
    model_file: Path
    stats_file: Path | None
    model_dir: Path


def resolve_model_files(path: Path) -> tuple[Path, Path | None]:
    """Model zip and its VecNormalize file for ``path`` (a model folder or a zip).

    A folder prefers ``best_model.zip`` with ``best_vecnormalize.pkl``, the statistics
    saved with it; else ``model.zip`` with ``vecnormalize.pkl``.

    Raises:
        EvaluationError: If no model is found.
    """
    if path.is_dir():
        for stem, stats in (("best_model", "best_vecnormalize"), ("model", "vecnormalize")):
            if (path / f"{stem}.zip").is_file():
                pkl = path / f"{stats}.pkl"
                return path / f"{stem}.zip", pkl if pkl.is_file() else None
        msg = f"no best_model.zip or model.zip in {path}"
        raise EvaluationError(msg)
    if not path.is_file():
        msg = f"model {path} not found"
        raise EvaluationError(msg)
    name = "best_vecnormalize.pkl" if path.stem.startswith("best_") else "vecnormalize.pkl"
    pkl = path.with_name(name)
    return path, pkl if pkl.is_file() else None


def check_feature_spec(model_dir: Path, spec: FeatureSpec, n_inputs: int) -> None:
    """Raise if the model was trained on a different observation layout.

    Raises:
        EvaluationError: On a different feature list or input size.
    """
    saved = model_dir / "feature_spec.json"
    if saved.is_file():
        trained = FeatureSpec.from_dict(json.loads(saved.read_text(encoding="utf-8")))
        if trained.names != spec.names:
            msg = (
                f"the model was trained on {trained.size} features "
                f"({trained.n_transit_slots} transit slots); this config builds {spec.size} "
                f"({spec.n_transit_slots}). Retrain with the current config."
            )
            raise EvaluationError(msg)
    if n_inputs != spec.size:
        msg = f"the model takes {n_inputs} inputs but the observation has {spec.size}"
        raise EvaluationError(msg)


def load_model(path: Path, config: Config) -> ModelBundle:
    """Load a trained model and its statistics, checking the observation layout.

    Raises:
        EvaluationError: If files are missing or the layout differs.
    """
    model_file, stats_file = resolve_model_files(path)
    model_dir = model_file.parent
    info_path = model_dir / "run_info.json"
    algo = "ppo"
    if info_path.is_file():
        algo = str(json.loads(info_path.read_text(encoding="utf-8")).get("algo", "ppo"))
    model: BaseAlgorithm = (DQN if algo == "dqn" else PPO).load(model_file, device="cpu")
    space = model.observation_space
    n_inputs = int(space.shape[0]) if space is not None and space.shape else -1
    check_feature_spec(model_dir, build_feature_spec(config), n_inputs)
    normalizer = None
    if stats_file is not None:
        with stats_file.open("rb") as handle:
            normalizer = pickle.load(handle)  # noqa: S301  # nosec B301 - own artifact
        normalizer.training = False
    else:
        logger.warning("no VecNormalize statistics next to %s: using raw observations", model_file)
    logger.info("loaded %s model %s (statistics: %s)", algo, model_file, stats_file)
    return ModelBundle(model, normalizer, algo, model_file, stats_file, model_dir)


def build_policies(
    config: Config, panel: PairPanel, bundle: ModelBundle
) -> tuple[dict[str, PolicyFactory], ModelPolicy]:
    """Factories of the baselines, PPO and guarded PPO.

    Raises:
        EvaluationError: If a baseline has no tuned parameters for this config.
    """
    factories: dict[str, PolicyFactory] = {}
    try:
        for name in config.evaluation.baselines:
            factories[name] = fixed(build_policy(name, config, panel))
        fallback = build_policy("fallback", config, panel)
    except TuningError as exc:
        raise EvaluationError(str(exc)) from exc
    model_policy = ModelPolicy(bundle.model, bundle.normalizer)

    def ppo(_run: Any) -> ModelPolicy:
        return ModelPolicy(bundle.model, bundle.normalizer)

    factories[PPO_NAME] = ppo
    factories[GUARDED] = guarded(ppo, fallback, config)
    return factories, model_policy


# --- running ----------------------------------------------------------------------------


def run_all(
    plan: Sequence[Scenario],
    config: Config,
    panel: PairPanel,
    segment: npt.ArrayLike,
    policies: Mapping[str, PolicyFactory],
    *,
    replications: int,
    explain_states: int,
) -> tuple[dict[str, Runs], StateSample]:
    """Run ``policies`` in every scenario; identical settings run once."""
    states = StateSample(rng=np.random.default_rng(np.random.SeedSequence([config.seed, 7])))
    cache: dict[str, Runs] = {}
    out: dict[str, Runs] = {}
    for scenario in plan:
        key = scenario.key(config)
        if key not in cache:
            cfg = scenario.apply(config)
            sample = None
            if scenario.name == BASE and PPO_NAME in policies and explain_states > 0:
                _, length = holdout_window(panel, cfg)
                states.per_day = max(1, math.ceil(explain_states / length))
                sample = (PPO_NAME, states)
            logger.info(
                "scenario %s: %d policies x %d replications",
                scenario.name,
                len(policies),
                replications,
            )
            cache[key] = run_scenario(
                scenario,
                cfg,
                panel,
                segment,
                policies,
                replications=replications,
                seed=config.seed,
                sample=sample,
            )
        else:
            logger.info("scenario %s equals an earlier one; reusing its runs", scenario.name)
        out[scenario.name] = cache[key]
    return out, states


def summarize_all(
    plan: Sequence[Scenario], runs: Mapping[str, Runs], config: Config
) -> dict[str, ScenarioSummary]:
    """Aggregate every scenario."""
    ev = config.evaluation
    return {s.name: aggregate(s, runs[s.name], ev.baselines, ev.confidence) for s in plan}


def gate_stress_names(plan: Sequence[Scenario]) -> list[str]:
    """Scenarios that enter Gate B besides the base case."""
    return [s.name for s in plan if s.group not in GATE_EXCLUDED_GROUPS]


def run_gate(
    plan: Sequence[Scenario],
    summaries: Mapping[str, ScenarioSummary],
    segments: Sequence[str],
    config: Config,
) -> GateResult:
    """Gate B from the aggregated results."""
    stress = gate_stress_names(plan)
    stats = {n: segment_table(summaries[n], segments) for n in (BASE, *stress)}
    return gate_b(
        stats,
        segments=segments,
        baselines=config.evaluation.baselines,
        candidate=PPO_NAME,
        base_scenario=BASE,
        stress_scenarios=stress,
        tolerance=config.evaluation.fill_rate_tolerance,
    )


# --- report -----------------------------------------------------------------------------


def _clean(value: Any) -> Any:
    """Replace NaN and infinities with None, recursively, for strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return _clean(value.item())
    return value


def _intervals(values: Mapping[str, Interval]) -> dict[str, Any]:
    return {k: v.to_dict() for k, v in values.items()}


def segment_savings(
    summary: ScenarioSummary, segments: Sequence[str], baselines: Sequence[str]
) -> dict[str, dict[str, float]]:
    """Per policy and segment: cost saving against the segment's best baseline (percent)."""
    out: dict[str, dict[str, float]] = {}
    for policy in summary.summaries:
        row = {}
        for seg in segments:
            metric = f"segment.{seg}.total_cost"
            best = best_policy(summary.summaries, baselines, metric)
            base_cost = summary.mean(best, metric)
            cost = summary.mean(policy, metric)
            row[seg] = 100.0 * (base_cost - cost) / base_cost if base_cost else math.nan
        out[policy] = row
    return out


def velocity_savings(
    summary: ScenarioSummary, segments: Sequence[str], baselines: Sequence[str], policy: str
) -> dict[str, float]:
    """Saving of ``policy`` per velocity class, each segment against its best baseline."""
    totals: dict[str, list[float]] = {}
    for seg in segments:
        velocity = seg.split("/")[1]
        metric = f"segment.{seg}.total_cost"
        best = best_policy(summary.summaries, baselines, metric)
        pair = totals.setdefault(velocity, [0.0, 0.0])
        pair[0] += summary.mean(best, metric)
        pair[1] += summary.mean(policy, metric)
    return {v: 100.0 * (b - c) / b if b else math.nan for v, (b, c) in totals.items()}


def diagnostics(summary: ScenarioSummary, max_k: int) -> dict[str, dict[str, Any]]:
    """Action and stock diagnostics per policy on the base case."""
    out: dict[str, dict[str, Any]] = {}
    for policy, stats in summary.summaries.items():
        d: dict[str, Any] = {"days_of_cover_held": stats["days_of_cover_held"].mean}
        if "action.entropy_bits" in stats:
            d["action_shares"] = [stats[f"action.share.{k:02d}"].mean for k in range(max_k + 1)]
            for key in ("entropy_bits", "top_k", "top_share", "share_k0", "share_kmax"):
                d[key] = stats[f"action.{key}"].mean
        for key in ("fallback_share", "fallback_switches"):
            if key in stats:
                d[key] = stats[key].mean
        out[policy] = d
    return out


def evaluate_hypotheses(  # noqa: PLR0917
    plan: Sequence[Scenario],
    runs: Mapping[str, Runs],
    summaries: Mapping[str, ScenarioSummary],
    segments: Sequence[str],
    stores: Sequence[str],
    config: Config,
) -> list[Hypothesis]:
    """H1 to H5 from the runs (``not evaluated`` where the runs were not made)."""
    ev = config.evaluation
    base = summaries[BASE]
    best = base.best_baseline
    out = [
        h1(
            base.mean(PPO_NAME, "total_cost"),
            base.mean(PPO_NAME, "fill_rate"),
            best,
            base.mean(best, "total_cost"),
            base.mean(best, "fill_rate"),
        ),
        h2(
            velocity_savings(base, segments, ev.baselines, PPO_NAME),
            ev.hypotheses.h2_uniform_tolerance_pp,
        ),
    ]
    floors = {float(s.label): s.name for s in plan if s.group == "floor"}
    low, high = min(floors, default=math.nan), max(floors, default=math.nan)
    if len(floors) >= 2:  # noqa: PLR2004
        diff = paired_differences(
            runs[floors[high]][PPO_NAME], runs[floors[low]][PPO_NAME], ev.confidence
        )
        by_floor = {
            f: {
                "worst_store_fill_rate": summaries[n].mean(PPO_NAME, "worst_store_fill_rate"),
                "total_cost": summaries[n].mean(PPO_NAME, "total_cost"),
            }
            for f, n in floors.items()
        }
        w, c = diff["worst_store_fill_rate"], diff["total_cost"]
        out.append(
            h3(
                by_floor,
                (w.mean, None if math.isnan(w.low) else w.low),
                (c.mean, None if math.isnan(c.low) else c.low),
            )
        )
    else:
        out.append(not_evaluated("H3", "fewer than two floors were run"))
    h4_name = next((s.name for s in plan if s.group == "h4"), None)
    if h4_name is None:
        out.append(not_evaluated("H4", "stress scenarios were not run (use --stress)"))
    else:
        stress = summaries[h4_name]

        def numbers(policy: str) -> dict[str, float]:
            return {
                "base_cost": base.mean(policy, "total_cost"),
                "stress_cost": stress.mean(policy, "total_cost"),
                "stress_breaches": stress.mean(policy, "floor_breaches"),
            }

        out.append(h4(numbers(GUARDED), best, numbers(best)))
    by_store = {
        s: {p: base.mean(p, f"store.{s}.snap_gap") for p in (PPO_NAME, best)} for s in stores
    }
    gap = base.paired.get(PPO_NAME, {}).get("snap_gap_mean_abs")
    gap_diff = (
        (math.nan, None) if gap is None else (gap.mean, None if math.isnan(gap.high) else gap.high)
    )
    out.append(
        h5(
            base.mean(PPO_NAME, "snap_gap_mean_abs"),
            best,
            base.mean(best, "snap_gap_mean_abs"),
            gap_diff,
            by_store,
        )
    )
    return out


def write_replications(path: Path, runs: Mapping[str, Runs]) -> None:
    """One row per scenario, policy and replication, every metric a column."""
    rows = [
        {"scenario": s, "policy": p, **m}
        for s, by_policy in runs.items()
        for p, reps in by_policy.items()
        for m in reps
    ]
    columns = ["scenario", "policy", *sorted({k for r in rows for k in r} - {"scenario", "policy"})]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_run_id(run_id: str) -> None:
    """Raise unless ``run_id`` is a safe folder name.

    Raises:
        EvaluationError: On an unsafe name.
    """
    if not RUN_ID_PATTERN.match(run_id):
        msg = f"run id {run_id!r} must be letters, digits, '.', '_' or '-' (at most 100)"
        raise EvaluationError(msg)


def evaluate(
    config: Config,
    model_path: Path,
    run_id: str,
    *,
    stress: bool = False,
    replications: int | None = None,
) -> Path:
    """Run the whole evaluation and write its outputs; returns the run folder.

    Raises:
        EvaluationError: On missing inputs, an untuned baseline or an unusable model.
    """
    check_run_id(run_id)
    try:
        resolved = resolve_fixed_order_cost(config)
    except TuningError as exc:
        raise EvaluationError(str(exc)) from exc
    ev = resolved.evaluation
    reps = ev.replications if replications is None else replications
    if reps < 1:
        msg = "replications must be at least 1"
        raise EvaluationError(msg)
    out_dir = ev.results_dir / run_id
    panel, velocity = load_inputs(resolved)
    keys = pair_segments(panel.cat_id, velocity)
    segments = sorted(set(keys.tolist()))
    stores = sorted(set(panel.store_id.tolist()))
    bundle = load_model(model_path, resolved)
    policies, model_policy = build_policies(resolved, panel, bundle)
    plan = scenario_plan(resolved, stress=stress)

    runs, states = run_all(
        plan,
        resolved,
        panel,
        velocity,
        policies,
        replications=reps,
        explain_states=ev.explain.n_states,
    )
    summaries = summarize_all(plan, runs, resolved)
    gate = run_gate(plan, summaries, segments, resolved)
    choice = gate.choice()
    hybrid_runs, _ = run_all(
        plan,
        resolved,
        panel,
        velocity,
        {HYBRID: hybrid(policies, [choice[k] for k in keys])},
        replications=reps,
        explain_states=0,
    )
    for name in runs:
        runs[name][HYBRID] = hybrid_runs[name][HYBRID]
    summaries = summarize_all(plan, runs, resolved)

    sample = states.states()
    importance = pd.DataFrame(columns=list(IMPORTANCE_COLUMNS))
    if sample.size:
        rng = np.random.default_rng(np.random.SeedSequence([resolved.seed, 11]))
        keep = rng.choice(len(sample), size=min(len(sample), ev.explain.n_states), replace=False)
        importance = permutation_importance(
            model_policy.predict_k,
            sample[keep],
            build_feature_spec(resolved).names,
            rng,
            n_repeats=ev.explain.n_repeats,
        )
    hypotheses = evaluate_hypotheses(plan, runs, summaries, segments, stores, resolved)
    holdout = resolved.data.split
    report = build_report(
        resolved,
        summaries,
        gate,
        hypotheses,
        importance,
        meta={
            "run_id": run_id,
            "model": str(bundle.model_file),
            "algo": bundle.algo,
            "replications": reps,
            "holdout": {
                "start": str(holdout.holdout_start),
                "end": str(holdout.holdout_end),
                "days": int(panel.offset(holdout.holdout_end))
                - int(panel.offset(holdout.holdout_start))
                + 1,
            },
            "n_pairs": panel.n_pairs,
            "stores": stores,
            "segments": segments,
            "stress_evaluated": stress,
            "explain_states": int(min(len(sample), ev.explain.n_states)),
        },
    )
    write_outputs(out_dir, report, runs, importance, bundle)
    return out_dir


def build_report(  # noqa: PLR0917 - the parts of one evaluation
    config: Config,
    summaries: Mapping[str, ScenarioSummary],
    gate: GateResult,
    hypotheses: Sequence[Hypothesis],
    importance: pd.DataFrame,
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    """The report dict (``metrics.json``) the figures and the summary are drawn from.

    Args:
        config: The resolved config.
        summaries: Every scenario's summary, the Hybrid included.
        gate: The Gate B result.
        hypotheses: H1 to H5.
        importance: Permutation importance, sorted.
        meta: ``run_id``, ``model``, ``algo``, ``replications``, ``holdout``, ``n_pairs``,
            ``stores``, ``segments``, ``stress_evaluated`` and ``explain_states``.
    """
    ev = config.evaluation
    base = summaries[BASE]
    segments = list(meta["segments"])
    report: dict[str, Any] = _clean(
        {
            **meta,
            "confidence": ev.confidence,
            "seed": config.seed,
            "floor": config.env.floor,
            "fixed_order_cost": config.costs.fixed_order_cost,
            "baselines": list(ev.baselines),
            "policies": [*ev.baselines, *LEARNED, HYBRID],
            "scenarios": {
                name: {
                    "group": s.scenario.group,
                    "label": s.scenario.label,
                    "shocks": s.scenario.shocks,
                    "overrides": [[k, v] for k, v in s.scenario.overrides],
                    "best_baseline": s.best_baseline,
                    "saving_pct": s.saving_pct,
                    "policies": {p: _intervals(m) for p, m in s.summaries.items()},
                    "paired": {p: _intervals(m) for p, m in s.paired.items()},
                }
                for name, s in summaries.items()
            },
            "segment_saving_pct": segment_savings(base, segments, ev.baselines),
            "diagnostics": diagnostics(base, config.env.max_days_of_cover),
            "thresholds": {
                **ev.diagnostics.model_dump(),
                "max_days_of_cover": config.env.max_days_of_cover,
            },
            "gate": gate.to_dict(),
            "hybrid": gate.choice(),
            "hypotheses": [h.to_dict() for h in hypotheses],
            "feature_importance": importance.head(ev.explain.top_k).to_dict("records"),
        }
    )
    return report


def write_outputs(
    out_dir: Path,
    report: dict[str, Any],
    runs: Mapping[str, Runs],
    importance: pd.DataFrame,
    bundle: ModelBundle,
) -> None:
    """Every file of the run folder, figures and summary included."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"

    def dump(name: str, data: Any) -> None:
        (out_dir / name).write_text(
            json.dumps(data, indent=2, allow_nan=False), encoding="utf-8", newline="\n"
        )

    written = figures.write_figures(report, fig_dir)
    try:
        history = find_history(bundle.model_dir.parent)
        for path in plot_reward_history(history, fig_dir):
            written[path.stem] = path
        report["training_history"] = str(history)
    except PlotError as exc:
        logger.warning("no training history for reward_over_time.png: %s", exc)
        report["training_history"] = None
    report["figures"] = sorted(p.name for p in written.values())
    dump(METRICS_FILE, report)
    dump(GATE_FILE, report["gate"])
    dump(HYPOTHESES_FILE, report["hypotheses"])
    with (out_dir / HYBRID_FILE).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["segment", "policy", "verdict"])
        for seg, policy in report["hybrid"].items():
            writer.writerow([seg, policy, report["gate"]["segments"][seg]["verdict"]])
    importance.to_csv(out_dir / IMPORTANCE_FILE, index=False, lineterminator="\n")
    write_replications(out_dir / REPLICATIONS_FILE, runs)
    write_summary(report, out_dir / "summary.md")
    logger.info("evaluation written to %s", out_dir)
