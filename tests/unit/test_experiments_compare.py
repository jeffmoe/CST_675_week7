"""Run comparison and winner selection (rl_inventory.experiments.compare)."""

from __future__ import annotations

import builtins
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from rl_inventory import cli
from rl_inventory.config import BASE_CONFIG_ENV_VAR
from rl_inventory.experiments import compare as cmp
from rl_inventory.experiments.spec import ExperimentError

REPO = Path(__file__).resolve().parents[2]
PPO = REPO / "configs" / "ppo.yaml"
REF = "rl-inventory-ppo-20261219-224211"
SEEDS = [20261209, 20261210, 20261211]


def write_run(
    root: Path,
    job: str,
    cost: float,
    fill: float,
    *,
    curve: Sequence[float] = (22000.0, 20000.0),
) -> None:
    out = root / job / "output"
    out.mkdir(parents=True)
    best = {
        "total_cost": cost,
        "fill_rate": fill,
        "worst_store_fill_rate": fill - 0.002,
        "floor_breaches": 12.0,
    }
    (out / "best_state.json").write_text(json.dumps({"best": best}), encoding="utf-8")
    steps = [1_000_000 * (i + 1) for i in range(len(curve))]
    pd.DataFrame(
        {
            "timestep": steps,
            "evaluation": range(1, len(curve) + 1),
            "total_cost": list(curve),
            "fill_rate": fill,
            "worst_store_fill_rate": fill,
            "floor_breaches": 10.0,
            "is_best": 0,
        }
    ).to_csv(out / "evaluations.csv", index=False)
    pd.DataFrame(
        {"timestep": [500_000, 500_000, 1_500_000], "reward": [-6.0, -5.0, -4.0], "world": 0}
    ).to_csv(out / "reward_history.csv", index=False)


def sweep_dir(tmp_path: Path, names: Sequence[str]) -> Path:
    folder = tmp_path / "configs" / "round2"
    folder.mkdir(parents=True)
    for name in names:
        data = {
            "name": name,
            "description": "test",
            "base_config": str(PPO),
            "seeds": SEEDS,
            "overrides": {"training.ppo.ent_coef": 0.001},
        }
        (folder / f"{name}.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    return folder


def fixture_sweep(
    tmp_path: Path, runs: dict[str, list[tuple[float, float]]], *, reference: tuple[float, float]
) -> tuple[Path, Path, Path]:
    """Fetched runs, a manifest and the sweep folder; returns (training, experiments, folder)."""
    training = tmp_path / "results" / "training"
    experiments = tmp_path / "results" / "experiments"
    jobs = []
    for name, results in runs.items():
        for i, (cost, fill) in enumerate(results, start=1):
            job = f"rl-inventory-round2-{name}-s{i}-20261220-000000"
            write_run(training, job, cost, fill)
            jobs.append({"experiment": name, "seed": SEEDS[i - 1], "job_name": job})
    write_run(training, REF, *reference)
    manifest = experiments / "round2" / "sweep.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"sweep": "round2", "jobs": jobs}), encoding="utf-8")
    return training, experiments, sweep_dir(tmp_path, list(runs))


def run_compare(
    tmp_path: Path, runs: dict[str, list[tuple[float, float]]], **kwargs: Any
) -> cmp.CompareResult:
    training, experiments, folder = fixture_sweep(tmp_path, runs, reference=(19294.6, 0.99805))
    return cmp.compare(
        cmp.CompareArgs(folder, REF, kwargs.pop("before", None), kwargs.pop("after", None)),
        training_results=training,
        experiments_results=experiments,
        fill_tolerance=0.0,
        window=2,
        expected_seeds=3,
        **kwargs,
    )


# --- summary and winner -----------------------------------------------------------------------


def test_the_cheapest_qualifying_experiment_wins(tmp_path: Path) -> None:
    result = run_compare(
        tmp_path,
        {
            "cheap-low-fill": [(15000.0, 0.990)] * 3,
            "ent-low": [(18000.0, 0.9982), (18400.0, 0.9981), (18200.0, 0.9983)],
            "lr-1e-3": [(18900.0, 0.9990)] * 3,
        },
    )
    assert result.winner is not None
    assert result.winner.experiment == "ent-low"
    by_name = {s.experiment: s for s in result.summaries}
    assert not by_name["cheap-low-fill"].qualifies
    assert by_name["ent-low"].cost == pytest.approx(18200.0)
    assert by_name["ent-low"].cost_sd == pytest.approx(200.0)
    assert by_name["ent-low"].saving_pct == pytest.approx(100 * (19294.6 - 18200) / 19294.6)
    text = result.comparison.read_text(encoding="utf-8")
    assert "**ent-low**" in text
    assert "| reference (`rl-inventory-ppo-20261219-224211`) | 1 | 19,294.6 |" in text
    assert "| cheap-low-fill | 3 | 15,000.0 | 0.0 | 0.9900 |" in text
    assert "holdout year was not read" in text
    assert "Final check" not in text
    assert result.figure.is_file()
    assert result.figure.stat().st_size > 10_000


def test_no_winner_keeps_the_current_best(tmp_path: Path) -> None:
    result = run_compare(tmp_path, {"gamma-095": [(19500.0, 0.9985)] * 3})
    assert result.winner is None
    text = result.comparison.read_text(encoding="utf-8")
    assert "No experiment beats the current best" in text
    assert REF in text


def test_an_experiment_with_missing_seeds_does_not_qualify(tmp_path: Path) -> None:
    result = run_compare(tmp_path, {"lr-1e-3": [(15000.0, 0.999)] * 2})
    assert result.winner is None
    assert not result.summaries[0].qualifies
    assert result.summaries[0].n_seeds == 2


def test_select_winner_breaks_ties_by_name() -> None:
    ref = cmp.RunValidation(
        "reference", None, REF, 100.0, 0.99, 0.98, 1.0, 100.0, pd.DataFrame(), pd.DataFrame()
    )

    def summary(name: str) -> cmp.ExperimentSummary:
        return cmp.ExperimentSummary(name, 3, 90.0, 1.0, 0.99, 0.98, 1.0, 10.0, True)

    assert cmp.select_winner([summary("b"), summary("a")], ref).experiment == "a"  # type: ignore[union-attr]


def test_winner_selection_never_reads_holdout_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runs = {"ent-low": [(18000.0, 0.9990)] * 3, "lr-1e-3": [(18500.0, 0.9990)] * 3}
    training, experiments, folder = fixture_sweep(tmp_path, runs, reference=(19294.6, 0.99805))
    holdout = tmp_path / "results" / "eval"
    for job in (REF, "rl-inventory-round2-lr-1e-3-s1-20261220-000000"):
        (holdout / job).mkdir(parents=True)
        (holdout / job / "metrics.json").write_text("{trap", encoding="utf-8")
        (holdout / job / "gate_b.json").write_text("{trap", encoding="utf-8")
    opened: list[str] = []
    real_open = builtins.open

    def spy(file: Any, *args: Any, **kwargs: Any) -> Any:
        opened.append(str(file))
        return real_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", spy)
    result = cmp.compare(
        cmp.CompareArgs(folder, REF),
        training_results=training,
        experiments_results=experiments,
        fill_tolerance=0.0,
        window=2,
        expected_seeds=3,
    )
    assert result.winner is not None
    assert result.winner.experiment == "ent-low"
    read = [p for p in opened if "results" in p]
    assert read
    assert not [p for p in read if Path(p).parent.parent.name == "eval" or "metrics.json" in p]
    assert all("training" in p or "experiments" in p for p in read)


def test_summaries_hold_only_validation_fields() -> None:
    fields = {f.name for f in cmp.ExperimentSummary.__dataclass_fields__.values()}
    assert not {f for f in fields if "holdout" in f or "gate" in f}


# --- holdout (final check) and errors ------------------------------------------------------


def eval_dir(root: Path, run_id: str, cost: float, verdicts: dict[str, str]) -> Path:
    out = root / run_id
    out.mkdir(parents=True)
    ppo = {
        "total_cost": {"mean": cost},
        "fill_rate": {"mean": 0.995},
        "worst_store_fill_rate": {"mean": 0.99},
        "floor_breaches": {"mean": 4.0},
    }
    (out / "metrics.json").write_text(
        json.dumps({"scenarios": {"base": {"policies": {"ppo": ppo}}}}), encoding="utf-8"
    )
    gate = {
        "overall": "mixed" if "pass" in verdicts.values() else "fail",
        "segments": {
            seg: {"verdict": v, "chosen_policy": "ppo" if v == "pass" else "ss"}
            for seg, v in verdicts.items()
        },
    }
    (out / "gate_b.json").write_text(json.dumps(gate), encoding="utf-8")
    return out


def test_final_check_adds_the_before_after_table(tmp_path: Path) -> None:
    before = eval_dir(
        tmp_path / "eval", REF, 50000.0, {"FOODS/fast": "fail", "HOBBIES/slow": "fail"}
    )
    after = eval_dir(
        tmp_path / "eval", "winner-job", 48000.0, {"FOODS/fast": "pass", "HOBBIES/slow": "fail"}
    )
    assert cmp.holdout_rows(before, after)[0] == ["Total cost", "50,000.0", "48,000.0", "-2,000.0"]
    rows = cmp.gate_rows(before, after)
    assert rows[0] == ["FOODS/fast", "fail (ss)", "pass (ppo)"]
    assert rows[-1] == ["**overall**", "fail", "mixed"]
    result = run_compare(tmp_path, {"ent-low": [(18000.0, 0.9990)] * 3}, before=before, after=after)
    text = result.comparison.read_text(encoding="utf-8")
    assert "## Final check: holdout year (winner only)" in text
    assert "| FOODS/fast | fail (ss) | pass (ppo) |" in text


def test_errors(tmp_path: Path) -> None:
    with pytest.raises(ExperimentError, match="both"):
        run_compare(tmp_path, {"a": [(1.0, 1.0)] * 3}, before=tmp_path)
    with pytest.raises(ExperimentError, match="not found"):
        cmp.holdout_rows(tmp_path / "x", tmp_path / "y")
    with pytest.raises(ExperimentError, match="aws fetch"):
        cmp.load_run(tmp_path / "nothing", "a", "nothing")
    empty = tmp_path / "e"
    folder = sweep_dir(empty, ["a"])
    with pytest.raises(ExperimentError, match="no jobs recorded"):
        cmp.compare(
            cmp.CompareArgs(folder, REF),
            training_results=empty,
            experiments_results=empty,
            fill_tolerance=0.0,
            window=2,
        )


def test_missing_jobs_are_fetched(tmp_path: Path) -> None:
    training, experiments, folder = fixture_sweep(
        tmp_path, {"a": [(18000.0, 0.999)] * 3}, reference=(19294.6, 0.99805)
    )
    moved = tmp_path / "moved"
    (training / REF).rename(moved)
    fetched: list[str] = []

    def fetch(job: str) -> None:
        fetched.append(job)
        moved.rename(training / job)

    cmp.compare(
        cmp.CompareArgs(folder, REF),
        training_results=training,
        experiments_results=experiments,
        fill_tolerance=0.0,
        window=2,
        fetch=fetch,
    )
    assert fetched == [REF]


def test_cli_compare(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fixture_sweep(tmp_path, {"a": [(18000.0, 0.999)] * 3}, reference=(19294.6, 0.99805))
    monkeypatch.setenv(BASE_CONFIG_ENV_VAR, str(REPO / "configs" / "base.yaml"))
    monkeypatch.chdir(tmp_path)
    code = cli.main(["experiments", "compare", "--dir", "configs/round2", "--reference-job", REF])
    assert code == 0
    assert (tmp_path / "results/experiments/round2/comparison.md").is_file()
    missing = cli.main(
        ["experiments", "compare", "--dir", "configs/round2", "--reference-job", "x"]
    )
    assert missing == 1


def test_a_control_job_in_the_manifest_is_the_reference_not_an_experiment(
    tmp_path: Path,
) -> None:
    training, experiments, folder = fixture_sweep(
        tmp_path, {"a": [(18000.0, 0.999)]}, reference=(19294.6, 0.99805)
    )
    manifest = experiments / "round2" / "sweep.json"
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["jobs"].append({"experiment": "control", "seed": SEEDS[0], "job_name": REF})
    manifest.write_text(json.dumps(data), encoding="utf-8")
    result = cmp.compare(
        cmp.CompareArgs(folder, REF),
        training_results=training,
        experiments_results=experiments,
        fill_tolerance=0.0,
        window=2,
        expected_seeds=1,
    )
    assert [s.experiment for s in result.summaries] == ["a"]
    assert result.winner is not None


def test_the_comparison_is_also_written_as_json(tmp_path: Path) -> None:
    result = run_compare(
        tmp_path,
        {"ent-low": [(18000.0, 0.9982)] * 3, "solo": [(18500.0, 0.999)] * 2},
    )
    record = json.loads((result.comparison.parent / cmp.COMPARISON_JSON).read_text("utf-8"))
    assert record["sweep"] == "round2"
    assert record["winner"] == "ent-low"
    assert record["reference"]["job"] == REF
    assert record["reference"]["cost"] == pytest.approx(19294.6)
    by_name = {e["experiment"]: e for e in record["experiments"]}
    assert by_name["ent-low"]["cost_sd"] == pytest.approx(0.0)
    assert not by_name["solo"]["qualifies"]
    assert len(record["runs"]) == 5
    assert {"job", "seed", "cost", "fill_rate", "final_cost"} <= set(record["runs"][0])


def test_one_seed_has_no_standard_deviation_in_the_json(tmp_path: Path) -> None:
    training, experiments, folder = fixture_sweep(
        tmp_path, {"a": [(19500.0, 0.999)]}, reference=(19294.6, 0.99805)
    )
    cmp.compare(
        cmp.CompareArgs(folder, REF),
        training_results=training,
        experiments_results=experiments,
        fill_tolerance=0.0,
        window=2,
        expected_seeds=1,
    )
    record = json.loads((experiments / "round2" / cmp.COMPARISON_JSON).read_text("utf-8"))
    assert record["experiments"][0]["cost_sd"] is None
    assert record["winner"] is None
