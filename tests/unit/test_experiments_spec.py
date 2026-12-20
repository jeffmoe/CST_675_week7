"""Experiment files and sweep folders (rl_inventory.experiments.spec)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from rl_inventory.config import load_config
from rl_inventory.experiments.spec import (
    ExperimentError,
    check_sweep,
    load_experiment,
    load_sweep,
    parse_experiment,
    resolved_config,
    sweep_name,
)

REPO = Path(__file__).resolve().parents[2]
PPO = REPO / "configs" / "ppo.yaml"
ROUND2 = REPO / "configs" / "experiments" / "round2"
SEEDS = [20261209, 20261210, 20261211]


def spec_data(**changes: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "name": "lr-1e-3",
        "description": "Bigger steps: the policy barely left uniform.",
        "base_config": str(PPO),
        "seeds": SEEDS,
        "overrides": {"training.ppo.learning_rate": 1.0e-3},
    }
    return {**data, **changes}


def write(folder: Path, name: str, **changes: Any) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.yaml"
    path.write_text(yaml.safe_dump(spec_data(name=name, **changes)), encoding="utf-8")
    return path


def test_a_valid_file_resolves_to_the_overridden_config(tmp_path: Path) -> None:
    spec = load_experiment(write(tmp_path / "round2", "lr-1e-3"))
    assert spec.settings() == ["training.ppo.learning_rate=0.001"]
    assert spec.seed_settings(7) == ["training.ppo.learning_rate=0.001", "training.seed=7"]
    config = resolved_config(spec, 20261210)
    training = config.require_training()
    assert training.ppo.learning_rate == pytest.approx(1e-3)
    assert training.seed == 20261210
    assert config.reward == load_config(PPO).reward


def test_a_reward_refinement_resolves(tmp_path: Path) -> None:
    spec = load_experiment(
        write(tmp_path / "round2", "cover", overrides={"reward.excess_cover_penalty": 0.002})
    )
    assert resolved_config(spec).reward.excess_cover_penalty == pytest.approx(0.002)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"name": "LR_big"}, "lowercase"),
        ({"name": "a" * 19}, "lowercase"),
        ({"seeds": list(range(10))}, "at most 9"),
        ({"name": "-lr"}, "lowercase"),
        ({"seeds": [1, 1]}, "distinct"),
        ({"seeds": []}, "seeds"),
        ({"description": ""}, "description"),
        ({"overrides": {"training.seed": 3}}, "holds fixed"),
        ({"overrides": {"seed": 3}}, "holds fixed"),
        ({"overrides": {"data.sample.mode": "full"}}, "holds fixed"),
        ({"overrides": {"evaluation.replications": 2}}, "holds fixed"),
        ({"overrides": {"training.evaluation.validation_days": 90}}, "holds fixed"),
        ({"overrides": {"training.total_timesteps": 10}}, "holds fixed"),
        ({"overrides": {"sagemaker.instance_type": "ml.g5.xlarge"}}, "holds fixed"),
        ({"extra": 1}, "extra"),
    ],
)
def test_invalid_fields_are_rejected(changes: dict[str, Any], match: str) -> None:
    with pytest.raises(ExperimentError, match=match):
        parse_experiment(spec_data(**changes))


@pytest.mark.parametrize(
    "overrides",
    [
        {"training.ppo.learning_rate": -1.0},
        {"training.ppo.no_such_knob": 1},
        {"rl.gamma": 1.5},
        {"reward.excess_cover_penalty": -0.1},
    ],
)
def test_overrides_that_break_the_config_are_rejected(
    tmp_path: Path, overrides: dict[str, Any]
) -> None:
    path = write(tmp_path / "round2", "bad", overrides=overrides)
    with pytest.raises(ExperimentError, match="valid config"):
        load_experiment(path)
    assert load_experiment(path, check=False).name == "bad"


def test_unreadable_or_non_mapping_files_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ExperimentError, match="cannot read"):
        load_experiment(tmp_path / "missing.yaml")
    listed = tmp_path / "list.yaml"
    listed.write_text("- 1\n- 2\n", encoding="utf-8")
    with pytest.raises(ExperimentError, match="mapping"):
        load_experiment(listed)
    broken = tmp_path / "broken.yaml"
    broken.write_text("name: [unclosed\n", encoding="utf-8")
    with pytest.raises(ExperimentError, match="cannot read"):
        load_experiment(broken)


def test_load_sweep_sorts_and_checks(tmp_path: Path) -> None:
    folder = tmp_path / "round2"
    write(folder, "lr-1e-4", overrides={"training.ppo.learning_rate": 1.0e-4})
    write(folder, "ent-low", overrides={"training.ppo.ent_coef": 0.001})
    specs = load_sweep(folder, max_runs=6)
    assert [s.name for s in specs] == ["ent-low", "lr-1e-4"]


def test_sweep_limits(tmp_path: Path) -> None:
    folder = tmp_path / "round2"
    for i in range(3):
        write(folder, f"e{i}", overrides={"training.ppo.ent_coef": 0.001 * (i + 1)})
    with pytest.raises(ExperimentError, match="at most 2"):
        load_sweep(folder, max_runs=2)
    with pytest.raises(ExperimentError, match="not found"):
        load_sweep(tmp_path / "nope", max_runs=6)
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ExperimentError, match="no experiment files"):
        load_sweep(empty, max_runs=6)


def test_sweep_members_must_share_seeds_and_base_and_have_unique_names() -> None:
    a = parse_experiment(spec_data(name="a"))
    with pytest.raises(ExperimentError, match="repeat"):
        check_sweep([a, parse_experiment(spec_data(name="a"))], 6)
    with pytest.raises(ExperimentError, match="seeds"):
        check_sweep([a, parse_experiment(spec_data(name="b", seeds=[1, 2, 3]))], 6)
    other = str(REPO / "configs" / "smoke.yaml")
    with pytest.raises(ExperimentError, match="base_config"):
        check_sweep([a, parse_experiment(spec_data(name="b", base_config=other))], 6)


def test_sweep_folder_names_must_be_job_name_safe(tmp_path: Path) -> None:
    assert sweep_name(tmp_path / "round2") == "round2"
    for bad in ("Round2", "round_2", "a-very-long-sweep-name"):
        with pytest.raises(ExperimentError, match="sweep folder name"):
            sweep_name(tmp_path / bad)


def test_the_round2_experiment_files_are_valid() -> None:
    specs = load_sweep(ROUND2, max_runs=load_config().experiments.max_runs)
    assert 1 <= len(specs) <= 6
    for spec in specs:
        assert spec.base_config == Path("configs/ppo.yaml")
        assert len(spec.seeds) == 3
        assert spec.seeds[0] == load_config(PPO).seed
        assert len(spec.description.split()) >= 10
        resolved_config(spec, spec.seeds[-1])


def test_a_control_run_and_a_shared_budget(tmp_path: Path) -> None:
    control = load_experiment(
        write(tmp_path / "short", "control", overrides={}, total_timesteps=6_000_000)
    )
    assert control.settings() == ["training.total_timesteps=6000000"]
    assert resolved_config(control).require_training().total_timesteps == 6_000_000
    other = parse_experiment(spec_data(name="lr", total_timesteps=6_000_000))
    check_sweep([control, other], 6)
    longer = parse_experiment(spec_data(name="long"))
    with pytest.raises(ExperimentError, match="total_timesteps"):
        check_sweep([control, longer], 6)
    with pytest.raises(ExperimentError, match="total_timesteps"):
        parse_experiment(spec_data(total_timesteps=0))
