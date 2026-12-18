"""Tests for PPO/DQN training (rl_inventory.training)."""

from __future__ import annotations

import csv
import json
import logging
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from fixtures.engine_factory import BASE_CONFIG
from fixtures.panel_factory import grid_paths, split_overrides
from rl_inventory import cli
from rl_inventory.config import Config, ConfigError, load_config
from rl_inventory.training import callbacks as cb
from rl_inventory.training import plots
from rl_inventory.training import train as tr

REPO = BASE_CONFIG.parents[1]
SMOKE = REPO / "configs" / "smoke.yaml"
PPO = REPO / "configs" / "ppo.yaml"

# 2 worlds x 2 items x 2 stores = 8 slots; 16 steps a rollout = 128 timesteps an update.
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
    "training.dqn.net_arch=[16]",
    "training.dqn.buffer_size=2000",
    "training.dqn.learning_starts=32",
    "training.dqn.batch_size=32",
    "training.evaluation.validation_days=14",
    "training.evaluation.eval_freq_timesteps=128",
    "training.checkpoint_freq_timesteps=128",
    "training.total_timesteps=256",
)


def tiny_config(tmp_path: Path, *extra: str) -> Config:
    return load_config(
        SMOKE,
        [*TINY, f"data.processed_dir={tmp_path / 'data'}", f"training.run_dir={tmp_path}", *extra],
        base_path=BASE_CONFIG,
    )


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("data")
    grid_paths(n_items=3, n_stores=2).to_parquet(folder / "demand_paths.parquet", index=False)
    return folder


def paths_for(tmp_path: Path, data_dir: Path) -> tr.RunPaths:
    return tr.RunPaths(
        data_dir=data_dir,
        model_dir=tmp_path / "model",
        output_dir=tmp_path / "output",
        checkpoint_dir=tmp_path / "checkpoints",
    )


# --- config ---------------------------------------------------------------------------


def test_ppo_and_smoke_configs_load() -> None:
    ppo = load_config(PPO, base_path=BASE_CONFIG).require_training()
    assert ppo.algo == "ppo"
    assert ppo.ppo.learning_rate == pytest.approx(3e-4)
    assert ppo.ppo.learning_rate_schedule == "linear"
    assert ppo.ppo.batch_size == 4096
    assert ppo.ppo.target_kl == pytest.approx(0.02)
    assert ppo.ppo.net_arch_pi == (256, 256)
    assert ppo.world.normalize_observations
    smoke = load_config(SMOKE, base_path=BASE_CONFIG).require_training()
    assert smoke.total_timesteps < ppo.total_timesteps
    assert smoke.device == "cpu"


def test_base_config_has_no_training_section() -> None:
    config = load_config(base_path=BASE_CONFIG)
    assert config.training is None
    with pytest.raises(ConfigError, match="no training settings"):
        config.require_training()


def test_training_seed_defaults_to_top_level_seed() -> None:
    config = load_config(SMOKE, ["seed=7"], base_path=BASE_CONFIG)
    assert config.training_seed == 7
    config = load_config(SMOKE, ["seed=7", "training.seed=11"], base_path=BASE_CONFIG)
    assert config.training_seed == 11


@pytest.mark.parametrize(
    "override",
    [
        "training.dqn.exploration_final_eps=1.5",
        "training.ppo.learning_rate=0",
        "training.ppo.clip_range=-0.1",
        "training.ppo.net_arch_pi=[]",
        "training.algo=a2c",
        "training.world.n_worlds=0",
    ],
)
def test_bad_training_values_are_rejected(override: str) -> None:
    with pytest.raises(ValidationError):
        load_config(SMOKE, [override], base_path=BASE_CONFIG)


def test_dqn_final_eps_cannot_exceed_initial() -> None:
    with pytest.raises(ValidationError, match="exploration_final_eps"):
        load_config(
            SMOKE,
            ["training.dqn.exploration_initial_eps=0.1", "training.dqn.exploration_final_eps=0.2"],
            base_path=BASE_CONFIG,
        )


# --- SageMaker-style arguments --------------------------------------------------------


def test_sagemaker_argv_and_environment() -> None:
    environ = {
        "SM_CHANNEL_TRAINING": "/opt/ml/input/data/training",
        "SM_MODEL_DIR": "/opt/ml/model",
        "SM_OUTPUT_DATA_DIR": "/opt/ml/output/data",
    }
    argv = ["--config", "configs/smoke.yaml", "--learning_rate", "0.001", "--gamma=0.95"]
    args = tr.parse_args([*argv, "--n-steps", "32", "--epsilon", "1.0"], environ)
    assert args.config_path == Path("configs/smoke.yaml")
    assert args.data_dir == Path("/opt/ml/input/data/training")
    assert args.model_dir == Path("/opt/ml/model")
    assert args.output_dir == Path("/opt/ml/output/data")
    assert args.checkpoint_dir == tr.SAGEMAKER_CHECKPOINT_DIR
    assert tr.hyperparameter_overrides(args.hyperparameters) == [
        "training.ppo.learning_rate=0.001",
        "rl.gamma=0.95",
        "training.ppo.n_steps=32",
        "training.dqn.exploration_initial_eps=1.0",
    ]


def test_flags_beat_environment_and_local_run_has_no_checkpoint_default() -> None:
    args = tr.parse_args(["--model-dir", "m", "--set", "seed=3"], {"SM_CHANNEL_TRAINING": "d"})
    assert args.model_dir == Path("m")
    assert args.data_dir == Path("d")
    assert args.checkpoint_dir is None
    assert args.overrides == ("seed=3",)


def test_shared_hyperparameters_follow_the_algo() -> None:
    assert tr.hyperparameter_overrides(["--algo", "dqn", "--learning_rate", "1e-4"]) == [
        "training.algo=dqn",
        "training.dqn.learning_rate=1e-4",
    ]
    assert tr.hyperparameter_overrides(["--batch_size", "64"], "dqn") == [
        "training.dqn.batch_size=64"
    ]
    assert tr.hyperparameter_overrides(["--training.ppo.ent_coef", "0"]) == [
        "training.ppo.ent_coef=0"
    ]


def test_resolve_arguments_routes_by_the_config_algo(tmp_path: Path) -> None:
    args = tr.parse_args(
        ["--config", str(SMOKE), "--set", "training.algo=dqn", "--learning_rate", "0.005"], {}
    )
    config = tr.resolve_arguments(args)
    assert config.require_training().dqn.learning_rate == pytest.approx(0.005)
    args = tr.parse_args(["--config", str(SMOKE), "--gamma", "0.95", "--total_timesteps", "9"], {})
    config = tr.resolve_arguments(args)
    assert config.rl.gamma == pytest.approx(0.95)
    assert config.require_training().total_timesteps == 9


@pytest.mark.parametrize(
    ("tokens", "message"),
    [
        (["--learning_rate"], "has no value"),
        (["stray"], "expected --key value"),
        (["--no_such_knob", "1"], "unknown hyperparameter"),
    ],
)
def test_malformed_hyperparameters(tokens: list[str], message: str) -> None:
    with pytest.raises(tr.TrainingError, match=message):
        tr.parse_args(tokens, {})


def test_linear_decay() -> None:
    decay = tr.LinearDecay(0.01)
    assert decay(1.0) == pytest.approx(0.01)
    assert decay(0.25) == pytest.approx(0.0025)


# --- metric lines ---------------------------------------------------------------------

ROW = {
    "reward": -0.84213,
    "total_cost": 123456.71,
    "fill_rate": 0.94121,
    "worst_store_fill_rate": 0.90131,
    "floor_breaches": 0,
}


def test_metric_line_format_matches_documented_regexes() -> None:
    line = cb.metric_line(12, ROW)
    assert line == (
        "METRIC episode=12 reward=-0.8421 cost=123456.7 fill_rate=0.9412 "
        "worst_fill=0.9013 breaches=0"
    )
    values = cb.parse_metric_line(line)
    train_names = {d["Name"] for d in cb.METRIC_DEFINITIONS if d["Name"].startswith("train:")}
    assert set(values) == train_names
    assert values["train:reward"] == pytest.approx(-0.8421)
    assert values["train:cost"] == pytest.approx(123456.7)
    assert values["train:floor_breaches"] == 0


def test_eval_line_matches_validation_regexes() -> None:
    values = cb.parse_metric_line(cb.eval_line(4096, 991.23, 0.95, 0.9))
    assert values == {
        "validation:cost": pytest.approx(991.2),
        "validation:fill_rate": pytest.approx(0.95),
        "validation:worst_fill_rate": pytest.approx(0.9),
    }


def test_documented_regexes_match_the_code() -> None:
    doc = (REPO / "docs" / "training.md").read_text(encoding="utf-8")
    for definition in cb.METRIC_DEFINITIONS:
        assert f"`{definition['Name']}`" in doc
        assert f"`{definition['Regex']}`" in doc


def test_is_better_needs_lower_cost_at_equal_or_higher_fill(tmp_path: Path) -> None:
    callback = cb.ValidationCallback(
        lambda _m, _n: {},
        eval_freq=10,
        model_dir=tmp_path,
        output_dir=tmp_path,
        fill_rate_tolerance=0.0,
    )
    assert callback.is_better({"total_cost": 100.0, "fill_rate": 0.95})
    callback.best = {"total_cost": 100.0, "fill_rate": 0.95}
    assert callback.is_better({"total_cost": 90.0, "fill_rate": 0.95})
    assert not callback.is_better({"total_cost": 90.0, "fill_rate": 0.94})
    assert not callback.is_better({"total_cost": 110.0, "fill_rate": 0.99})


# --- training runs --------------------------------------------------------------------


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_train_writes_artifacts_and_metric_lines(
    tmp_path: Path, data_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = tiny_config(tmp_path)
    with caplog.at_level(logging.INFO, logger="rl_inventory.training"):
        result = tr.train(config, paths_for(tmp_path, data_dir))
    assert result.num_timesteps == 256
    assert result.resumed_from is None
    model = tmp_path / "model"
    for name in (
        "model.zip",
        "vecnormalize.pkl",
        "feature_spec.json",
        "config.yaml",
        "run_info.json",
        "best_model.zip",
        "best_vecnormalize.pkl",
    ):
        assert (model / name).is_file(), name
    output = tmp_path / "output"
    assert (output / "figures" / plots.REWARD_FIGURE).is_file()
    assert (output / "figures" / plots.COST_FILL_FIGURE).is_file()
    assert any((output / "tensorboard").rglob("events.out.tfevents.*"))

    rows = read_rows(output / cb.HISTORY_FILE)
    assert tuple(rows[0]) == cb.HISTORY_COLUMNS
    assert [int(r["episode"]) for r in rows] == list(range(1, len(rows) + 1))
    assert len(rows) >= 2
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("METRIC ")]
    assert len(lines) == len(rows)
    reward = next(d["Regex"] for d in cb.METRIC_DEFINITIONS if d["Name"] == "train:reward")
    for line, row in zip(lines, rows, strict=True):
        match = re.search(reward, line)
        assert match is not None
        assert float(match.group(1)) == pytest.approx(float(row["reward"]), abs=1e-4)

    info = json.loads((model / "run_info.json").read_text(encoding="utf-8"))
    assert info["num_timesteps"] == 256
    assert info["metric_definitions"] == list(cb.METRIC_DEFINITIONS)
    evaluations = read_rows(output / cb.EVALUATIONS_FILE)
    assert [int(r["timestep"]) for r in evaluations] == [128, 256]


def test_resume_continues_the_timestep_count(tmp_path: Path, data_dir: Path) -> None:
    paths = paths_for(tmp_path, data_dir)
    first = tr.train(tiny_config(tmp_path), paths)
    episodes = len(read_rows(paths.output_dir / cb.HISTORY_FILE))
    assert cb.list_checkpoints(paths.checkpoint_dir) == [128, 256]

    second = tr.train(tiny_config(tmp_path, "training.total_timesteps=384"), paths)
    assert first.num_timesteps == 256
    assert second.resumed_from == 256
    assert second.num_timesteps == 384
    rows = read_rows(paths.output_dir / cb.HISTORY_FILE)
    assert len(rows) > episodes
    assert [int(r["episode"]) for r in rows] == list(range(1, len(rows) + 1))
    assert int(rows[-1]["timestep"]) <= 384
    assert cb.list_checkpoints(paths.checkpoint_dir) == [256, 384]  # keep_checkpoints = 2
    info = json.loads((paths.model_dir / "run_info.json").read_text(encoding="utf-8"))
    assert info["resumed_from"] == 256


def test_resume_drops_rows_written_after_the_checkpoint(tmp_path: Path, data_dir: Path) -> None:
    paths = paths_for(tmp_path, data_dir)
    tr.train(tiny_config(tmp_path), paths)
    kept = read_rows(paths.output_dir / cb.HISTORY_FILE)
    with (paths.output_dir / cb.HISTORY_FILE).open("a", encoding="utf-8") as handle:
        handle.write("999,999,0,0,0,0,0,0,0,0,0,0,\n")  # a row from after the checkpoint
    tr.train(tiny_config(tmp_path, "training.total_timesteps=384"), paths)
    rows = read_rows(paths.output_dir / cb.HISTORY_FILE)
    assert rows[: len(kept)] == kept
    assert all(r["episode"] != "999" for r in rows)


def test_incomplete_checkpoint_is_ignored(tmp_path: Path) -> None:
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    for steps in (100, 200):
        cb.checkpoint_paths(folder, steps)["model"].write_bytes(b"")
        cb.checkpoint_paths(folder, steps)["outputs"].mkdir()
    cb.checkpoint_paths(folder, 100)["complete"].write_text("100\n", encoding="utf-8")
    assert cb.list_checkpoints(folder) == [100]
    assert cb.list_checkpoints(tmp_path / "missing") == []


def test_dqn_backup_trains(tmp_path: Path, data_dir: Path) -> None:
    config = tiny_config(
        tmp_path, "training.algo=dqn", "training.world.normalize_observations=false"
    )
    result = tr.train(config, paths_for(tmp_path, data_dir))
    assert result.num_timesteps >= 256
    assert (tmp_path / "model" / "model.zip").is_file()
    assert not (tmp_path / "model" / "vecnormalize.pkl").exists()
    steps = cb.list_checkpoints(tmp_path / "checkpoints")[-1]
    assert cb.checkpoint_paths(tmp_path / "checkpoints", steps)["replay_buffer"].is_file()


def test_missing_demand_paths(tmp_path: Path) -> None:
    with pytest.raises(tr.TrainingError, match="not found"):
        tr.train(tiny_config(tmp_path), paths_for(tmp_path, tmp_path / "empty"))


def test_missing_fixed_order_cost(tmp_path: Path, data_dir: Path) -> None:
    config = tiny_config(
        tmp_path, "costs.fixed_order_cost=null", f"baselines.calibrated_path={tmp_path / 'k.yaml'}"
    )
    with pytest.raises(tr.TrainingError):
        tr.train(config, paths_for(tmp_path, data_dir))


def test_validation_slice_must_fit(tmp_path: Path) -> None:
    config = tiny_config(tmp_path, "training.evaluation.validation_days=425")
    with pytest.raises(tr.TrainingError, match="validation"):
        tr.validation_split(config)


def test_validation_slice_is_cut_from_the_training_window(tmp_path: Path) -> None:
    config = tiny_config(tmp_path)
    cut, start, days = tr.validation_split(config)
    split = config.data.split
    assert days == 14
    assert cut.data.split.train_end < start <= split.train_end < split.holdout_start
    assert (split.train_end - start).days + 1 == days


# --- plots and CLI --------------------------------------------------------------------


def write_history(path: Path, rows: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cb.HISTORY_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for i in range(rows):
            writer.writerow(
                {
                    **dict.fromkeys(cb.HISTORY_COLUMNS, 0),
                    "episode": i + 1,
                    "reward": -1 + i / rows,
                    "total_cost": 100 - i,
                    "fill_rate": 0.95,
                    "worst_store_fill_rate": 0.9,
                    "shock": "jump" if i == 1 else "",
                }
            )


def test_plot_reward_history(tmp_path: Path) -> None:
    write_history(tmp_path / "run" / "output" / cb.HISTORY_FILE, 6)
    history = plots.find_history(tmp_path / "run")
    written = plots.plot_reward_history(history, tmp_path / "figs", window=3)
    assert [p.name for p in written] == [plots.REWARD_FIGURE, plots.COST_FILL_FIGURE]
    assert all(p.stat().st_size > 0 for p in written)


def test_plot_errors(tmp_path: Path) -> None:
    with pytest.raises(plots.PlotError):
        plots.find_history(tmp_path)
    write_history(tmp_path / cb.HISTORY_FILE, 0)
    with pytest.raises(plots.PlotError):
        plots.plot_reward_history(tmp_path / cb.HISTORY_FILE, tmp_path)


def test_cli_plot_training(tmp_path: Path) -> None:
    write_history(tmp_path / "run" / cb.HISTORY_FILE, 4)
    out = tmp_path / "figs"
    code = cli.main(["plot-training", str(tmp_path / "run"), "--out", str(out)])
    assert code == 0
    assert (out / plots.REWARD_FIGURE).is_file()
    assert cli.main(["plot-training", str(tmp_path / "nothing")]) != 0


def test_cli_train(tmp_path: Path, data_dir: Path) -> None:
    sets = [f"--set={o}" for o in TINY]
    code = cli.main(
        [
            "train",
            "--config",
            str(SMOKE),
            *sets,
            f"--set=training.run_dir={tmp_path}",
            "--data-dir",
            str(data_dir),
        ]
    )
    assert code == 0
    assert (tmp_path / "model" / "model.zip").is_file()


def test_cli_train_needs_training_settings() -> None:
    assert cli.main(["train"]) != 0


def test_script_main(tmp_path: Path, data_dir: Path) -> None:
    argv = ["--config", str(SMOKE), *[f"--set={o}" for o in TINY]]
    argv += [f"--set=training.run_dir={tmp_path}", "--data-dir", str(data_dir)]
    assert tr.main([*argv, "--total_timesteps", "128"]) == 0
    assert tr.main(["--no_such_knob", "1"]) == 1
