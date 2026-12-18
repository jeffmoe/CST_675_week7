"""Train the shared policy (plan Sections 3.2, 3.3 and 4.2); also the SageMaker entry point.

Run locally with ``rl-inventory train --config configs/ppo.yaml`` or as a script, the
way SageMaker runs it::

    python -m rl_inventory.training.train --config configs/ppo.yaml --n_epochs 5

Folders come from the flags or SageMaker's environment variables:

==================  ======================  ==========================================
Flag                Environment variable    Local default
==================  ======================  ==========================================
``--data-dir``      ``SM_CHANNEL_TRAINING`` ``data.processed_dir``
``--model-dir``     ``SM_MODEL_DIR``        ``training.run_dir / model``
``--output-dir``    ``SM_OUTPUT_DATA_DIR``  ``training.run_dir / output``
``--checkpoint-dir`` (SageMaker:            ``training.run_dir / checkpoints``
                    ``/opt/ml/checkpoints``)
==================  ======================  ==========================================

The data folder holds ``demand_paths.parquet`` and, optionally, ``calibrated.yaml``
(the K from ``rl-inventory baselines calibrate-k``). Every other flag is a
hyperparameter, ``--key value`` as SageMaker passes them: a short name from
:data:`HYPERPARAMETER_ALIASES` or a dotted config path (``--training.ppo.n_epochs 5``).

Training uses the training window minus its last ``training.evaluation.validation_days``,
which are kept for validation; the holdout year is never touched. A run resumes from the
newest checkpoint in the checkpoint folder (managed spot interruptions).
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import logging
import os
import subprocess  # nosec B404 - only runs a fixed `git rev-parse HEAD`
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import CallbackList
from stable_baselines3.common.vec_env import VecEnv, VecNormalize

from rl_inventory.config import Config, ConfigError, load_config
from rl_inventory.demand.pipeline import DEMAND_PATHS_FILE
from rl_inventory.env.coupled_env import SharedPolicyVecEnv
from rl_inventory.env.panel import PairPanel, panel_from_paths
from rl_inventory.policies.tuning import TuningError, resolve_fixed_order_cost
from rl_inventory.training.callbacks import (
    HISTORY_FILE,
    METRIC_DEFINITIONS,
    Evaluator,
    ResumableCheckpointCallback,
    RewardHistoryCallback,
    ValidationCallback,
    checkpoint_paths,
    list_checkpoints,
    restore_outputs,
)
from rl_inventory.training.plots import plot_reward_history

logger = logging.getLogger(__name__)

SAGEMAKER_CHECKPOINT_DIR = Path("/opt/ml/checkpoints")
CALIBRATED_FILE = "calibrated.yaml"

HYPERPARAMETER_ALIASES: dict[str, str] = {
    "algo": "training.algo",
    "total_timesteps": "training.total_timesteps",
    "seed": "training.seed",
    "device": "training.device",
    "demand_source": "training.demand_source",
    "checkpoint_freq_timesteps": "training.checkpoint_freq_timesteps",
    "gamma": "rl.gamma",
    "n_worlds": "training.world.n_worlds",
    "items_per_world": "training.world.items_per_world",
    "normalize_observations": "training.world.normalize_observations",
    "validation_days": "training.evaluation.validation_days",
    "eval_freq_timesteps": "training.evaluation.eval_freq_timesteps",
    "gae_lambda": "training.ppo.gae_lambda",
    "n_steps": "training.ppo.n_steps",
    "n_epochs": "training.ppo.n_epochs",
    "clip_range": "training.ppo.clip_range",
    "ent_coef": "training.ppo.ent_coef",
    "vf_coef": "training.ppo.vf_coef",
    "max_grad_norm": "training.ppo.max_grad_norm",
    "target_kl": "training.ppo.target_kl",
    "net_arch_pi": "training.ppo.net_arch_pi",
    "net_arch_vf": "training.ppo.net_arch_vf",
    "epsilon": "training.dqn.exploration_initial_eps",
    "exploration_initial_eps": "training.dqn.exploration_initial_eps",
    "exploration_final_eps": "training.dqn.exploration_final_eps",
    "exploration_fraction": "training.dqn.exploration_fraction",
    "buffer_size": "training.dqn.buffer_size",
    "learning_starts": "training.dqn.learning_starts",
    "train_freq": "training.dqn.train_freq",
    "gradient_steps": "training.dqn.gradient_steps",
    "target_update_interval": "training.dqn.target_update_interval",
    "net_arch": "training.dqn.net_arch",
}
"""Short hyperparameter names and their config paths."""

ALGO_HYPERPARAMETERS = ("learning_rate", "learning_rate_schedule", "batch_size")
"""Names shared by PPO and DQN; they go to the section of the chosen ``algo``."""


class TrainingError(ValueError):
    """Raised when training cannot start (bad arguments, missing data, no K)."""


# --- arguments --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TrainArgs:
    """Parsed command line of a training run.

    Attributes:
        config_path: Override YAML (``configs/ppo.yaml``), or None.
        overrides: Dotted ``key=value`` overrides from ``--set``.
        data_dir, model_dir, output_dir, checkpoint_dir: Folders, or None for defaults.
        hyperparameters: The remaining ``--key value`` tokens, routed by
            :func:`hyperparameter_overrides` once the config's ``algo`` is known.
    """

    config_path: Path | None
    overrides: tuple[str, ...]
    data_dir: Path | None
    model_dir: Path | None
    output_dir: Path | None
    checkpoint_dir: Path | None
    hyperparameters: tuple[str, ...] = ()


def _key(flag: str) -> str:
    return flag.lstrip("-").replace("-", "_")


def hyperparameter_overrides(tokens: Sequence[str], algo: str | None = None) -> list[str]:
    """Turn ``--key value`` / ``--key=value`` tokens into dotted overrides.

    Shared names (:data:`ALGO_HYPERPARAMETERS`) go to the section of ``algo``, which is
    the ``--algo`` among ``tokens`` if given, else ``algo``, else ``ppo``.

    Raises:
        TrainingError: On a token that is not a flag, a flag without a value, or an
            unknown short name.
    """
    pairs: list[tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if not token.startswith("--"):
            msg = f"expected --key value, got {token!r}"
            raise TrainingError(msg)
        if "=" in token:
            flag, value = token.split("=", 1)
            i += 1
        else:
            if i + 1 >= len(tokens):
                msg = f"hyperparameter {token} has no value"
                raise TrainingError(msg)
            flag, value = token, tokens[i + 1]
            i += 2
        pairs.append((_key(flag), value))
    chosen = next((str(yaml.safe_load(v)) for k, v in pairs if k == "algo"), algo or "ppo")
    out = []
    for key, value in pairs:
        if "." in key:
            path = key
        elif key in ALGO_HYPERPARAMETERS:
            path = f"training.{chosen}.{key}"
        elif key in HYPERPARAMETER_ALIASES:
            path = HYPERPARAMETER_ALIASES[key]
        else:
            known = sorted([*HYPERPARAMETER_ALIASES, *ALGO_HYPERPARAMETERS])
            msg = f"unknown hyperparameter {key!r}; use a dotted config path or one of {known}"
            raise TrainingError(msg)
        out.append(f"{path}={value}")
    return out


def parse_args(argv: Sequence[str], environ: Mapping[str, str] | None = None) -> TrainArgs:
    """Parse SageMaker-style arguments; folders fall back to the ``SM_*`` variables.

    Raises:
        TrainingError: On malformed hyperparameters.
    """
    env = os.environ if environ is None else environ
    parser = argparse.ArgumentParser(prog="rl_inventory.training.train", allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    parser.add_argument("--data-dir", "--data_dir", type=Path, default=None)
    parser.add_argument("--model-dir", "--model_dir", type=Path, default=None)
    parser.add_argument("--output-dir", "--output_dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", "--checkpoint_dir", type=Path, default=None)
    known, rest = parser.parse_known_args(list(argv))
    hyperparameter_overrides(rest)  # fail fast on malformed tokens

    def folder(value: Path | None, variable: str) -> Path | None:
        if value is not None:
            return value
        raw = env.get(variable)
        return Path(raw) if raw else None

    on_sagemaker = bool(env.get("SM_MODEL_DIR"))
    checkpoint = known.checkpoint_dir or (SAGEMAKER_CHECKPOINT_DIR if on_sagemaker else None)
    return TrainArgs(
        config_path=known.config,
        overrides=tuple(known.overrides),
        data_dir=folder(known.data_dir, "SM_CHANNEL_TRAINING"),
        model_dir=folder(known.model_dir, "SM_MODEL_DIR"),
        output_dir=folder(known.output_dir, "SM_OUTPUT_DATA_DIR"),
        checkpoint_dir=checkpoint,
        hyperparameters=tuple(rest),
    )


@dataclasses.dataclass(frozen=True)
class RunPaths:
    """The folders of one training run."""

    data_dir: Path
    model_dir: Path
    output_dir: Path
    checkpoint_dir: Path

    @classmethod
    def resolve(cls, config: Config, args: TrainArgs | None = None) -> RunPaths:
        """Folders from ``args``, else the config's defaults."""
        run_dir = config.require_training().run_dir
        a = args or TrainArgs(None, (), None, None, None, None)
        return cls(
            data_dir=a.data_dir or config.data.processed_dir,
            model_dir=a.model_dir or run_dir / "model",
            output_dir=a.output_dir or run_dir / "output",
            checkpoint_dir=a.checkpoint_dir or run_dir / "checkpoints",
        )


# --- config, data and environments ------------------------------------------------------


def resolve_config(config: Config, paths: RunPaths) -> Config:
    """Point the config at the data folder and fill K from ``calibrated.yaml``.

    Raises:
        TrainingError: If K is neither set nor calibrated.
    """
    calibrated = paths.data_dir / CALIBRATED_FILE
    baselines = config.baselines
    if calibrated.is_file():
        baselines = baselines.model_copy(update={"calibrated_path": calibrated})
    data = config.data.model_copy(update={"processed_dir": paths.data_dir})
    updated = config.model_copy(update={"data": data, "baselines": baselines})
    try:
        return resolve_fixed_order_cost(updated)
    except TuningError as exc:
        raise TrainingError(str(exc)) from exc


def validation_split(config: Config) -> tuple[Config, dt.date, int]:
    """Config whose training window ends before the validation slice.

    Returns:
        The training config, the first validation day and the slice length.

    Raises:
        TrainingError: If no episode fits in what is left of the training window.
    """
    t = config.require_training()
    split = config.data.split
    days = t.evaluation.validation_days
    cut = split.train_end - dt.timedelta(days=days)
    needed = config.env.episode_length + max(config.env.observation.demand_windows)
    if (cut - split.train_start).days + 1 < needed:
        msg = (
            f"the training window {split.train_start}..{split.train_end} minus "
            f"{days} validation days cannot hold a {config.env.episode_length}-day episode"
        )
        raise TrainingError(msg)
    new_split = split.model_copy(update={"train_end": cut})
    data = config.data.model_copy(update={"split": new_split})
    return config.model_copy(update={"data": data}), cut + dt.timedelta(days=1), days


def load_panel(config: Config, train_end: dt.date) -> PairPanel:
    """Panel of the demand paths, with ``mu`` and prices from ``train_start..train_end``.

    Raises:
        TrainingError: If the demand paths are missing.
    """
    path = config.data.processed_dir / DEMAND_PATHS_FILE
    if not path.is_file():
        msg = f"{path} not found; run `rl-inventory demand fit` or pass --data-dir"
        raise TrainingError(msg)
    return panel_from_paths(pd.read_parquet(path), config.data.split.train_start, train_end)


def make_train_env(panel: PairPanel, config: Config, seed: int) -> SharedPolicyVecEnv:
    """The training VecEnv: domain randomization and shocks as configured."""
    t = config.require_training()
    return SharedPolicyVecEnv(
        panel,
        config,
        t.world.n_worlds,
        seed=seed,
        demand_source=t.demand_source,
        items_per_world=t.world.items_per_world,
    )


def make_eval_env(
    panel: PairPanel, config: Config, start: dt.date, days: int
) -> SharedPolicyVecEnv:
    """One world of every item over the validation slice, base case, no shocks."""
    t = config.require_training()
    return SharedPolicyVecEnv(
        panel,
        config,
        1,
        seed=config.training_seed + 1,
        randomize=False,
        shocks=False,
        demand_source=t.demand_source,
        start=panel.offset(start),
        episode_length=days,
    )


def wrap(env: VecEnv, config: Config) -> VecEnv:
    """VecNormalize on observations only (rewards are already scaled), if configured."""
    world = config.require_training().world
    if not world.normalize_observations:
        return env
    return VecNormalize(env, norm_obs=True, norm_reward=False, clip_obs=world.clip_observations)


def make_evaluator(env: SharedPolicyVecEnv, n_episodes: int, seed: int) -> Evaluator:
    """Deterministic validation episodes; returns mean raw cost and fill rates."""

    def evaluate(model: BaseAlgorithm, norm: VecNormalize | None) -> dict[str, float]:
        results = []
        for episode in range(n_episodes):
            env.seed(seed + episode)
            obs = np.asarray(env.reset())
            while True:
                x = np.asarray(norm.normalize_obs(obs)) if norm is not None else obs
                actions, _ = model.predict(x, deterministic=True)
                env.step_async(np.asarray(actions, dtype=np.int64))
                raw, _, dones, infos = env.step_wait()
                obs = np.asarray(raw)
                if dones.any():
                    results.append(infos[0]["world_metrics"])
                    break
        keys = ("total_cost", "fill_rate", "worst_store_fill_rate", "floor_breaches")
        return {k: float(np.mean([r[k] for r in results])) for k in keys}

    return evaluate


class LinearDecay:
    """Learning rate falling linearly from ``initial`` to 0 over training."""

    def __init__(self, initial: float) -> None:
        self.initial = initial

    def __call__(self, progress_remaining: float) -> float:
        """SB3 passes the remaining share of training, 1 at the start and 0 at the end."""
        return self.initial * progress_remaining


def _rate(value: float, schedule: str) -> float | LinearDecay:
    return LinearDecay(value) if schedule == "linear" else value


def build_model(config: Config, env: VecEnv, tensorboard_dir: Path) -> BaseAlgorithm:
    """A new PPO or DQN model from the training config."""
    t = config.require_training()
    common: dict[str, Any] = {
        "gamma": config.rl.gamma,
        "seed": config.training_seed,
        "device": t.device,
        "tensorboard_log": str(tensorboard_dir),
        "verbose": 0,
    }
    if t.algo == "ppo":
        p = t.ppo
        rollout = p.n_steps * env.num_envs
        if rollout % p.batch_size:
            logger.warning(
                "rollout of %d slot-steps is not a multiple of batch_size %d",
                rollout,
                p.batch_size,
            )
        return PPO(
            "MlpPolicy",
            env,
            learning_rate=_rate(p.learning_rate, p.learning_rate_schedule),
            n_steps=p.n_steps,
            batch_size=min(p.batch_size, rollout),
            n_epochs=p.n_epochs,
            gae_lambda=p.gae_lambda,
            clip_range=p.clip_range,
            ent_coef=p.ent_coef,
            vf_coef=p.vf_coef,
            max_grad_norm=p.max_grad_norm,
            target_kl=p.target_kl,
            policy_kwargs={"net_arch": {"pi": list(p.net_arch_pi), "vf": list(p.net_arch_vf)}},
            **common,
        )
    d = t.dqn
    return DQN(
        "MlpPolicy",
        env,
        learning_rate=_rate(d.learning_rate, d.learning_rate_schedule),
        buffer_size=d.buffer_size,
        learning_starts=d.learning_starts,
        batch_size=d.batch_size,
        train_freq=d.train_freq,
        gradient_steps=d.gradient_steps,
        target_update_interval=d.target_update_interval,
        exploration_initial_eps=d.exploration_initial_eps,
        exploration_final_eps=d.exploration_final_eps,
        exploration_fraction=d.exploration_fraction,
        policy_kwargs={"net_arch": list(d.net_arch)},
        **common,
    )


def load_model(
    config: Config,
    base_env: SharedPolicyVecEnv,
    checkpoint_dir: Path,
    steps: int,
    tensorboard_dir: Path,
) -> tuple[BaseAlgorithm, VecEnv]:
    """Model and environment restored from the checkpoint at ``steps``."""
    t = config.require_training()
    files = checkpoint_paths(checkpoint_dir, steps)
    env: VecEnv = base_env
    if t.world.normalize_observations:
        norm = VecNormalize.load(str(files["vecnormalize"]), base_env)
        norm.training, norm.norm_reward = True, False
        env = norm
    if t.algo == "ppo":
        ppo = PPO.load(
            files["model"], env=env, device=t.device, tensorboard_log=str(tensorboard_dir)
        )
        return ppo, env
    dqn = DQN.load(files["model"], env=env, device=t.device, tensorboard_log=str(tensorboard_dir))
    if files["replay_buffer"].is_file():
        dqn.load_replay_buffer(files["replay_buffer"])
    return dqn, env


def git_sha() -> str | None:
    """``$GIT_SHA``, or the checked-out commit if git is available, else None."""
    if os.environ.get("GIT_SHA"):
        return os.environ["GIT_SHA"]
    try:
        result = subprocess.run(  # nosec B603 B607 - fixed arguments
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = result.stdout.strip()
    return sha if result.returncode == 0 and sha else None


# --- the run ----------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class TrainResult:
    """What a run produced.

    Attributes:
        num_timesteps: Timesteps trained in total, resumed ones included.
        resumed_from: Timesteps of the checkpoint resumed from, or None.
        paths: The run's folders.
        artifacts: Files written, by name.
    """

    num_timesteps: int
    resumed_from: int | None
    paths: RunPaths
    artifacts: dict[str, Path]


def train(config: Config, paths: RunPaths) -> TrainResult:
    """Train (or resume) and write every artifact.

    Raises:
        TrainingError: If the data, K or the training window are missing or too short.
    """
    began = time.perf_counter()
    config = resolve_config(config, paths)
    t = config.require_training()
    train_config, val_start, val_days = validation_split(config)
    panel = load_panel(config, train_config.data.split.train_end)
    for folder in (paths.model_dir, paths.output_dir, paths.checkpoint_dir):
        folder.mkdir(parents=True, exist_ok=True)
    tensorboard_dir = paths.output_dir / "tensorboard"
    seed = config.training_seed
    checkpoints = list_checkpoints(paths.checkpoint_dir)
    resumed_from = checkpoints[-1] if checkpoints else None
    base_env = make_train_env(panel, train_config, seed)
    if resumed_from is None:
        env = wrap(base_env, config)
        model = build_model(config, env, tensorboard_dir)
    else:
        logger.info("resuming from the checkpoint at %d timesteps", resumed_from)
        base_env.seed(seed + resumed_from)
        restore_outputs(paths.checkpoint_dir, resumed_from, paths.output_dir)
        model, env = load_model(
            config, base_env, paths.checkpoint_dir, resumed_from, tensorboard_dir
        )
    logger.info(
        "%s on %d slots (%d worlds x %d items x %d stores); validation from %s for %d days",
        t.algo.upper(),
        env.num_envs,
        base_env.n_worlds,
        base_env.n_items,
        base_env.n_stores,
        val_start,
        val_days,
    )
    eval_env = make_eval_env(panel, config, val_start, val_days)
    history = RewardHistoryCallback(paths.output_dir / HISTORY_FILE)
    validation = ValidationCallback(
        make_evaluator(eval_env, t.evaluation.n_episodes, seed + 1),
        eval_freq=t.evaluation.eval_freq_timesteps,
        model_dir=paths.model_dir,
        output_dir=paths.output_dir,
        fill_rate_tolerance=t.evaluation.fill_rate_tolerance,
    )
    checkpoint = ResumableCheckpointCallback(
        paths.checkpoint_dir,
        save_freq=t.checkpoint_freq_timesteps,
        output_dir=paths.output_dir,
        keep=t.keep_checkpoints,
        save_replay_buffer=t.algo == "dqn",
    )
    remaining = t.total_timesteps - model.num_timesteps
    if remaining > 0:
        model.learn(
            remaining,
            callback=CallbackList([history, validation, checkpoint]),
            reset_num_timesteps=resumed_from is None,
            tb_log_name=t.algo,
        )
        if validation.last_timestep != model.num_timesteps:
            validation.run_evaluation()
        checkpoint.save()
    else:
        logger.info("already trained for %d timesteps", model.num_timesteps)
    artifacts = save_artifacts(model, env, config, paths, resumed_from=resumed_from, began=began)
    return TrainResult(model.num_timesteps, resumed_from, paths, artifacts)


def save_artifacts(
    model: BaseAlgorithm,
    env: VecEnv,
    config: Config,
    paths: RunPaths,
    *,
    resumed_from: int | None,
    began: float,
) -> dict[str, Path]:
    """Write the model, normalizer, feature spec, config, run info and plots."""
    out: dict[str, Path] = {}
    out["model"] = paths.model_dir / "model.zip"
    model.save(out["model"])
    if isinstance(env, VecNormalize):
        out["vecnormalize"] = paths.model_dir / "vecnormalize.pkl"
        env.save(str(out["vecnormalize"]))
    base = env.venv if isinstance(env, VecNormalize) else env
    spec = base.feature_spec if isinstance(base, SharedPolicyVecEnv) else None
    if spec is not None:
        out["feature_spec"] = paths.model_dir / "feature_spec.json"
        out["feature_spec"].write_text(json.dumps(spec.to_dict(), indent=2), encoding="utf-8")
    out["config"] = paths.model_dir / "config.yaml"
    out["config"].write_text(
        yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False), encoding="utf-8"
    )
    info = {
        "algo": config.require_training().algo,
        "num_timesteps": model.num_timesteps,
        "num_envs": env.num_envs,
        "resumed_from": resumed_from,
        "git_sha": git_sha(),
        "seconds": round(time.perf_counter() - began, 1),
        "finished": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "metric_definitions": list(METRIC_DEFINITIONS),
    }
    out["run_info"] = paths.model_dir / "run_info.json"
    out["run_info"].write_text(json.dumps(info, indent=2), encoding="utf-8")
    best = paths.model_dir / "best_model.zip"
    if best.is_file():
        out["best_model"] = best
    history = paths.output_dir / HISTORY_FILE
    if history.is_file():
        out["reward_history"] = history
        figures = plot_reward_history(
            history,
            paths.output_dir / "figures",
            window=config.require_training().plot_rolling_window,
        )
        out.update({f"figure_{p.stem}": p for p in figures})
    for name, path in out.items():
        logger.info("artifact %s: %s", name, path)
    return out


def resolve_arguments(args: TrainArgs) -> Config:
    """Load the config of ``args``, hyperparameters routed by the config's ``algo``.

    Raises:
        TrainingError: On an unknown hyperparameter.
        ConfigError: If no training section was given or a value is out of bounds.
    """
    base = load_config(args.config_path, args.overrides)
    algo = base.training.algo if base.training is not None else None
    extra = hyperparameter_overrides(args.hyperparameters, algo)
    config = load_config(args.config_path, [*args.overrides, *extra]) if extra else base
    config.require_training()
    return config


def run(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None) -> TrainResult:
    """Parse the arguments, load the config and train.

    Raises:
        TrainingError: On bad arguments or inputs.
        ConfigError: If no training section was given.
    """
    args = parse_args(sys.argv[1:] if argv is None else argv, environ)
    config = resolve_arguments(args)
    return train(config, RunPaths.resolve(config, args))


def main(argv: Sequence[str] | None = None) -> int:
    """Script entry point (SageMaker runs this)."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        result = run(argv)
    except (TrainingError, ConfigError, ValueError) as exc:
        logger.error("training failed: %s", exc)
        return 1
    logger.info("trained for %d timesteps", result.num_timesteps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
