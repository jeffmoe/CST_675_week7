"""Evaluation end to end on tiny synthetic data: tune, train, evaluate.

One module fixture tunes the baselines and trains a tiny PPO model; the tests then run
``rl-inventory evaluate`` on it and check the runner's pieces on the same panel.
"""

from __future__ import annotations

import csv
import dataclasses
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fixtures.engine_factory import BASE_CONFIG
from fixtures.panel_factory import grid_paths, split_overrides
from rl_inventory import cli
from rl_inventory.config import Config, load_config
from rl_inventory.evaluation import pipeline as pl
from rl_inventory.evaluation import runner as rn
from rl_inventory.evaluation.explain import permutation_importance
from rl_inventory.evaluation.stress import base_case, scenario_plan
from rl_inventory.policies.base import IntArray, ObsArray, PolicyContext

SMOKE = BASE_CONFIG.parent / "smoke.yaml"
# Tiny training (as in test_training) and coarse tuning grids (as in test_policies_tuning).
TINY = (
    *split_overrides(),
    "env.episode_length=12",
    "costs.fixed_order_cost=0.2",
    "training.world.n_worlds=2",
    "training.world.items_per_world=2",
    "training.ppo.n_steps=16",
    "training.ppo.batch_size=64",
    "training.ppo.n_epochs=1",
    "training.ppo.net_arch_pi=[16]",
    "training.ppo.net_arch_vf=[16]",
    "training.evaluation.validation_days=14",
    "training.evaluation.eval_freq_timesteps=128",
    "training.checkpoint_freq_timesteps=128",
    "training.total_timesteps=256",
    "baselines.tuning.n_years=1",
    "baselines.tuning.horizon_days=60",
    "baselines.tuning.n_jobs=1",
    "baselines.tuning.base_stock.target_days.step=2.0",
    "baselines.tuning.ss.reorder_days.step=3.0",
    "baselines.tuning.ss.target_days.step=4.0",
    "baselines.tuning.capped_base_stock.target_days.step=5.0",
    "baselines.tuning.capped_base_stock.cap_days.step=2.0",
)


@dataclasses.dataclass(frozen=True)
class Workspace:
    root: Path
    data: Path
    model: Path
    overrides: tuple[str, ...]

    def args(self, *extra: str) -> list[str]:
        return ["--config", str(SMOKE), *[f"--set={o}" for o in (*self.overrides, *extra)]]

    def config(self, *extra: str) -> Config:
        return load_config(SMOKE, [*self.overrides, *extra], base_path=BASE_CONFIG)


@pytest.fixture(scope="module")
def ws(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    root = tmp_path_factory.mktemp("evaluation")
    data = root / "data"
    data.mkdir()
    grid_paths(n_items=3, n_stores=2).to_parquet(data / "demand_paths.parquet", index=False)
    overrides = (
        *TINY,
        f"data.processed_dir={data}",
        f"baselines.results_dir={root / 'baselines'}",
        f"baselines.calibrated_path={root / 'calibrated.yaml'}",
        f"training.run_dir={root / 'run'}",
        f"evaluation.results_dir={root / 'eval'}",
        "evaluation.explain.n_states=40",
        "evaluation.explain.n_repeats=1",
    )
    w = Workspace(root, data, root / "run" / "model", overrides)
    assert cli.main(["baselines", "tune", *w.args()]) == 0
    assert cli.main(["train", *w.args(), "--data-dir", str(data)]) == 0
    return w


def _evaluate(ws: Workspace, run_id: str, *extra: str) -> int:
    return cli.main(["evaluate", *ws.args(), "--model", str(ws.model), "--run-id", run_id, *extra])


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


# --- end to end -------------------------------------------------------------------------


def test_cli_evaluate_writes_every_output(ws: Workspace) -> None:
    assert _evaluate(ws, "quick", "--replications", "2") == 0
    out = ws.root / "eval" / "quick"
    for name in (
        "summary.md",
        "metrics.json",
        "gate_b.json",
        "hypotheses.json",
        "hybrid_policy.csv",
        "feature_importance.csv",
        "replications.csv",
    ):
        assert (out / name).is_file(), name
    for figure in (
        "reward_over_time",
        "cost_by_policy",
        "cost_components_by_policy",
        "fill_rate_by_store",
        "floor_tradeoff",
        "snap_gap",
        "segment_heatmap",
        "action_histogram",
        "feature_importance",
    ):
        path = out / "figures" / f"{figure}.png"
        assert path.is_file(), figure
        assert path.stat().st_size > 0
    gate = _json(out / "gate_b.json")
    assert gate["gate"] == "B"
    assert not gate["stress_evaluated"]
    assert gate["overall"] in {"fail", "incomplete"}
    assert all(s["chosen_policy"] != "ppo" for s in gate["segments"].values())
    hyps = {h["id"]: h for h in _json(out / "hypotheses.json")}
    assert list(hyps) == ["H1", "H2", "H3", "H4", "H5"]
    assert hyps["H4"]["status"] == "not evaluated"
    report = _json(out / "metrics.json")
    assert report["replications"] == 2
    assert set(report["scenarios"]) == {"base", "floor=0.9", "floor=0.925", "floor=0.95"}
    base = report["scenarios"]["base"]
    assert set(base["policies"]) == {*report["baselines"], "ppo", "ppo_guarded", "hybrid"}
    cost = base["policies"]["ppo"]["total_cost"]
    assert cost["low"] <= cost["mean"] <= cost["high"]
    assert cost["n"] == 2
    with (out / "replications.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4 * 7 * 2
    importance = pd.read_csv(out / "feature_importance.csv")
    assert list(importance.columns) == list(pl.IMPORTANCE_COLUMNS)
    with (out / "hybrid_policy.csv").open(encoding="utf-8") as handle:
        assert next(csv.reader(handle)) == ["segment", "policy", "verdict"]


@pytest.mark.slow
def test_cli_evaluate_with_stress_is_reproducible(ws: Workspace) -> None:
    assert _evaluate(ws, "stress-a", "--stress", "--replications", "2") == 0
    assert _evaluate(ws, "stress-b", "--stress", "--replications", "2") == 0
    a = _json(ws.root / "eval" / "stress-a" / "metrics.json")
    b = _json(ws.root / "eval" / "stress-b" / "metrics.json")
    assert a["scenarios"] == b["scenarios"]
    assert a["stress_evaluated"]
    assert "h4=warehouse+shocks" in a["scenarios"]
    assert "base_lead_days=4" in a["scenarios"]
    hyps = {h["id"]: h for h in a["hypotheses"]}
    assert hyps["H4"]["status"] in {"supported", "not supported"}
    assert a["gate"]["stress_evaluated"]
    assert len(a["gate"]["scenarios"]) > 1
    assert "floor=0.95" not in a["gate"]["scenarios"]
    assert (ws.root / "eval" / "stress-a" / "figures" / "stress_results.png").is_file()


def test_cli_evaluate_errors(ws: Workspace, tmp_path: Path) -> None:
    assert _evaluate(ws, "bad/../id") == 1
    assert cli.main(["evaluate", *ws.args(), "--model", str(tmp_path), "--run-id", "x"]) == 1
    untuned = ws.args(f"baselines.results_dir={tmp_path / 'none'}")
    assert cli.main(["evaluate", *untuned, "--model", str(ws.model), "--run-id", "x"]) == 1
    no_data = ws.args(f"data.processed_dir={tmp_path}")
    assert cli.main(["evaluate", *no_data, "--model", str(ws.model), "--run-id", "x"]) == 1
    with pytest.raises(SystemExit):
        _evaluate(ws, "x", "--replications", "0")


def test_model_trained_on_another_layout_is_rejected(ws: Workspace) -> None:
    config = ws.config("env.transit_slots=9")
    with pytest.raises(rn.EvaluationError, match="Retrain"):
        pl.load_model(ws.model, config)


# --- model files and inputs -------------------------------------------------------------


def test_resolve_model_files(tmp_path: Path) -> None:
    with pytest.raises(rn.EvaluationError, match=r"no best_model\.zip"):
        pl.resolve_model_files(tmp_path)
    with pytest.raises(rn.EvaluationError, match="not found"):
        pl.resolve_model_files(tmp_path / "missing.zip")
    (tmp_path / "model.zip").write_bytes(b"x")
    assert pl.resolve_model_files(tmp_path) == (tmp_path / "model.zip", None)
    (tmp_path / "vecnormalize.pkl").write_bytes(b"x")
    (tmp_path / "best_model.zip").write_bytes(b"x")
    assert pl.resolve_model_files(tmp_path) == (tmp_path / "best_model.zip", None)
    (tmp_path / "best_vecnormalize.pkl").write_bytes(b"x")
    assert pl.resolve_model_files(tmp_path) == (
        tmp_path / "best_model.zip",
        tmp_path / "best_vecnormalize.pkl",
    )
    assert pl.resolve_model_files(tmp_path / "model.zip") == (
        tmp_path / "model.zip",
        tmp_path / "vecnormalize.pkl",
    )


def test_check_run_id() -> None:
    pl.check_run_id("smoke-2026.12_a")
    for bad in ("", "a/b", "..\\x", "a b", "x" * 101):
        with pytest.raises(rn.EvaluationError):
            pl.check_run_id(bad)


def test_segments_from_column_or_velocity_terciles(ws: Workspace) -> None:
    config = ws.config()
    panel, velocity = pl.load_inputs(config)
    assert set(velocity.tolist()) <= {"slow", "medium", "fast"}
    frame = pd.read_parquet(ws.data / "demand_paths.parquet")
    labelled = frame.assign(segment="medium")
    assert set(pl.read_segments(labelled, panel, config).tolist()) == {"medium"}
    first = labelled[["store_id", "item_id"]].iloc[0]
    partial = labelled[(labelled.store_id != first.store_id) | (labelled.item_id != first.item_id)]
    with pytest.raises(rn.EvaluationError, match="no velocity segment"):
        pl.read_segments(partial, panel, config)
    keys = rn.pair_segments(panel.cat_id, velocity)
    assert all("/" in k for k in keys.tolist())


# --- runner pieces ----------------------------------------------------------------------


def test_common_random_numbers(ws: Workspace) -> None:
    config = ws.config("env.shocks.probability=1.0")
    panel, _ = pl.load_inputs(config)
    window = rn.holdout_window(panel, config)
    a = rn.draw_replication(panel, config, window, 0, seed=1, shocks=False)
    again = rn.draw_replication(panel, config, window, 0, seed=1, shocks=False)
    shocked = rn.draw_replication(panel, config, window, 0, seed=1, shocks=True)
    other = rn.draw_replication(panel, config, window, 1, seed=1, shocks=False)
    assert a.inputs.fixed_demand is not None
    assert again.inputs.fixed_demand is not None
    assert other.inputs.fixed_demand is not None
    np.testing.assert_array_equal(a.inputs.fixed_demand, again.inputs.fixed_demand)
    np.testing.assert_array_equal(a.inputs.fixed_delay, shocked.inputs.fixed_delay)
    assert shocked.shock_kind in {"jump", "drop"}
    assert not np.array_equal(a.inputs.fixed_demand, other.inputs.fixed_demand)


def test_run_scenario_records_actions_of_learned_policies(ws: Workspace) -> None:
    config = ws.config()
    panel, velocity = pl.load_inputs(config)
    bundle = pl.load_model(ws.model, config)
    policies, _ = pl.build_policies(config, panel, bundle)
    keys = rn.pair_segments(panel.cat_id, velocity)
    runs = rn.run_scenario(
        base_case(),
        config,
        panel,
        keys,
        {p: policies[p] for p in ("ss", "ppo")},
        replications=1,
        seed=config.seed,
    )
    ss, ppo = runs["ss"][0], runs["ppo"][0]
    assert ss["replication"] == ppo["replication"] == 0.0
    assert 0.0 <= ss["fill_rate"] <= 1.0
    assert "action.entropy_bits" in ppo
    assert "action.entropy_bits" not in ss


def test_holdout_window_needs_forecasts(ws: Workspace) -> None:
    config = ws.config()
    panel, _ = pl.load_inputs(config)
    start, length = rn.holdout_window(panel, config)
    assert length >= 1
    gappy = dataclasses.replace(panel, forecast_mean=panel.forecast_mean.copy())
    gappy.forecast_mean[0, start] = np.nan
    with pytest.raises(rn.EvaluationError, match="no forecast"):
        rn.holdout_window(gappy, config)


class _Model:
    def predict(
        self,
        observation: Any,
        state: Any = None,
        episode_start: Any = None,
        deterministic: bool = False,
    ) -> tuple[Any, Any]:
        x = np.asarray(observation)
        return (x[:, 0] > 0).astype(np.int64) * 30, None


class _Scale:
    def normalize_obs(self, obs: Any) -> Any:
        return np.asarray(obs) - 1.0


def _context(n: int) -> PolicyContext:
    return PolicyContext(
        day=0,
        inventory_position=np.zeros(n, dtype=np.int64),
        forecast_mean=np.full(n, 2.0),
        forecast_window=np.full((n, 3), 2.0),
        dispersion_window=np.full((n, 3), 0.1),
        mu=np.full(n, 2.0),
        holding=np.full(n, 0.1),
        lost_sale=np.full(n, 1.0),
        fixed_order=1.0,
        lead_time_days=2,
        max_days_of_cover=21,
    )


def test_model_policy_normalizes_and_clips() -> None:
    policy = rn.ModelPolicy(_Model(), _Scale())
    obs = np.array([[2.0, 0.0], [0.5, 0.0], [np.nan, 0.0]], dtype=np.float32)
    assert policy.predict_k(obs).tolist() == [30, 0, 0]
    out = policy.act(obs, _context(3))
    assert policy.last_actions is not None
    assert policy.last_actions.tolist() == [21, 0, 0]
    assert out.tolist() == [42, 0, 0]
    with pytest.raises(rn.EvaluationError, match="observations"):
        policy.act(None, _context(3))


class _Fixed:
    def __init__(self, units: int, *, uses_observation: bool = False) -> None:
        self.units = units
        self.uses_observation = uses_observation
        self.seen: list[ObsArray | None] = []

    def act(self, observation: ObsArray | None, context: PolicyContext) -> IntArray:
        self.seen.append(observation)
        return np.full(context.n_slots, self.units, dtype=np.int64)


def test_hybrid_policy_orders_per_segment_choice() -> None:
    a, b = _Fixed(1), _Fixed(5, uses_observation=True)
    policy = rn.HybridPolicy({"a": a, "b": b, "unused": _Fixed(9)}, ["a", "b", "a"])
    assert policy.uses_observation
    assert set(policy.members) == {"a", "b"}
    obs = np.zeros((3, 2), dtype=np.float32)
    assert policy.act(obs, _context(3)).tolist() == [1, 5, 1]
    assert a.seen == [None]
    assert b.seen[0] is obs
    with pytest.raises(rn.EvaluationError, match="unknown"):
        rn.HybridPolicy({"a": a}, ["a", "c"])


def test_best_policy_and_segment_table() -> None:
    from rl_inventory.evaluation.metrics import confidence_interval

    def iv(v: float) -> Any:
        return confidence_interval([v], 0.95)

    summaries = {
        "ss": {"total_cost": iv(5.0), "segment.F/slow.total_cost": iv(2.0)},
        "base_stock": {"total_cost": iv(4.0), "segment.F/slow.total_cost": iv(3.0)},
    }
    assert rn.best_policy(summaries, ["ss", "base_stock"], "total_cost") == "base_stock"
    assert rn.best_policy(summaries, ["ss", "base_stock"], "segment.F/slow.total_cost") == "ss"
    with pytest.raises(rn.EvaluationError):
        rn.best_policy(summaries, ["newsvendor"], "total_cost")


def test_permutation_importance_ranks_the_feature_used() -> None:
    rng = np.random.default_rng(0)
    states = rng.normal(size=(200, 3)).astype(np.float32)

    def predict(x: Any) -> Any:
        return (np.asarray(x)[:, 1] > 0).astype(np.int64) * 10

    table = permutation_importance(predict, states, ["a", "b", "c"], rng, n_repeats=2)
    assert table["feature"].tolist()[0] == "b"
    assert table.loc[0, "mean_abs_change"] > 1.0
    assert table.loc[1:, "mean_abs_change"].tolist() == [0.0, 0.0]
    assert math.isclose(table.loc[0, "share_changed"] * 10, table.loc[0, "mean_abs_change"])
    with pytest.raises(ValueError, match="feature names"):
        permutation_importance(predict, states, ["a"], rng, n_repeats=1)
    with pytest.raises(ValueError, match="non-empty"):
        permutation_importance(predict, np.empty((0, 3)), ["a", "b", "c"], rng, n_repeats=1)


def test_gate_excludes_the_floor_grid(ws: Workspace) -> None:
    plan = scenario_plan(ws.config(), stress=True)
    names = pl.gate_stress_names(plan)
    assert not any(n.startswith("floor=") for n in names)
    assert "h4=warehouse+shocks" in names
    assert "base" not in names
