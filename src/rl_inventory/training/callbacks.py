"""Training callbacks: reward history, METRIC log lines, evaluation and checkpoints.

* :class:`RewardHistoryCallback` appends one row to ``reward_history.csv`` per completed
  world-episode and logs one ``METRIC`` line in the fixed format of
  :func:`metric_line`, which :data:`METRIC_DEFINITIONS` parses for CloudWatch.
* :class:`ValidationCallback` evaluates the policy on the validation slice (the end of
  the training window, never the holdout year) and keeps ``best_model.zip``.
* :class:`ResumableCheckpointCallback` saves everything a resumed run needs.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from stable_baselines3.common.base_class import BaseAlgorithm
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecNormalize

logger = logging.getLogger(__name__)
metric_logger = logging.getLogger("rl_inventory.training.metrics")

HISTORY_FILE = "reward_history.csv"
EVALUATIONS_FILE = "evaluations.csv"
BEST_STATE_FILE = "best_state.json"
HISTORY_COLUMNS = (
    "timestep",
    "episode",
    "world",
    "reward",
    "total_cost",
    "holding_cost",
    "lost_sales_cost",
    "ordering_cost",
    "fill_rate",
    "worst_store_fill_rate",
    "floor_breaches",
    "orders_per_pair_week",
    "shock",
)
EVALUATION_COLUMNS = (
    "timestep",
    "evaluation",
    "total_cost",
    "fill_rate",
    "worst_store_fill_rate",
    "floor_breaches",
    "is_best",
)

NUMBER = r"(-?[0-9]+(?:\.[0-9]+)?)"
METRIC_DEFINITIONS: tuple[dict[str, str], ...] = (
    {"Name": "train:episode", "Regex": r"METRIC episode=([0-9]+) "},
    {"Name": "train:reward", "Regex": rf"METRIC episode=[0-9]+ reward={NUMBER} "},
    {"Name": "train:cost", "Regex": rf"METRIC .* cost={NUMBER} "},
    {"Name": "train:fill_rate", "Regex": rf"METRIC .* fill_rate={NUMBER} "},
    {"Name": "train:worst_fill_rate", "Regex": rf"METRIC .* worst_fill={NUMBER} "},
    {"Name": "train:floor_breaches", "Regex": r"METRIC .* breaches=([0-9]+)"},
    {"Name": "validation:cost", "Regex": rf"EVAL timestep=[0-9]+ cost={NUMBER} "},
    {"Name": "validation:fill_rate", "Regex": rf"EVAL .* fill_rate={NUMBER} "},
    {"Name": "validation:worst_fill_rate", "Regex": rf"EVAL .* worst_fill={NUMBER}"},
)
"""SageMaker ``metric_definitions``: each regex captures one number from the log lines."""


def metric_line(episode: int, row: Mapping[str, Any]) -> str:
    """``METRIC episode=12 reward=-0.8421 cost=123456.7 fill_rate=0.9412 ...``.

    The format is fixed: :data:`METRIC_DEFINITIONS` depends on it.
    """
    return (
        f"METRIC episode={episode} reward={float(row['reward']):.4f} "
        f"cost={float(row['total_cost']):.1f} fill_rate={float(row['fill_rate']):.4f} "
        f"worst_fill={float(row['worst_store_fill_rate']):.4f} "
        f"breaches={int(row['floor_breaches'])}"
    )


def eval_line(timestep: int, cost: float, fill: float, worst: float) -> str:
    """``EVAL timestep=... cost=... fill_rate=... worst_fill=...`` (fixed format)."""
    return f"EVAL timestep={timestep} cost={cost:.1f} fill_rate={fill:.4f} worst_fill={worst:.4f}"


def parse_metric_line(line: str) -> dict[str, float]:
    """Values a CloudWatch metric definition would capture from ``line``."""
    out: dict[str, float] = {}
    for definition in METRIC_DEFINITIONS:
        match = re.search(definition["Regex"], line)
        if match:
            out[definition["Name"]] = float(match.group(1))
    return out


def _append(path: Path, columns: tuple[str, ...], row: Mapping[str, Any]) -> None:
    new = not path.is_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, lineterminator="\n")
        if new:
            writer.writeheader()
        writer.writerow({c: row[c] for c in columns})


def last_episode(path: Path) -> int:
    """Highest ``episode`` in a history CSV, 0 if there is none."""
    if not path.is_file():
        return 0
    with path.open(newline="", encoding="utf-8") as handle:
        episodes = [int(r["episode"]) for r in csv.DictReader(handle)]
    return max(episodes, default=0)


class RewardHistoryCallback(BaseCallback):
    """Log every completed world-episode to a CSV, a METRIC line and TensorBoard.

    ``reward`` is the mean over the world's slots of the episode's summed scaled reward
    (the learning signal, ``-cost / (mu * price)`` per day). Costs are raw currency from
    the world's ``world_metrics``.

    Args:
        path: The CSV (appended to, so a resumed run continues it).
    """

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path
        self.episode = last_episode(path)
        self._returns: npt.NDArray[np.float64] | None = None
        self.rows: list[dict[str, Any]] = []

    def _on_step(self) -> bool:
        rewards = np.asarray(self.locals["rewards"], dtype=np.float64)
        dones = np.asarray(self.locals["dones"], dtype=bool)
        infos: list[dict[str, Any]] = self.locals["infos"]
        if self._returns is None or len(self._returns) != len(rewards):
            self._returns = np.zeros(len(rewards))
        self._returns += rewards
        if not dones.any():
            return True
        worlds = np.asarray([info.get("world", -1) for info in infos])
        for info in infos:
            metrics = info.get("world_metrics")
            if metrics is None:
                continue
            members = dones & (worlds == info.get("world", -1))
            self._record(float(self._returns[members].mean()), int(info.get("world", -1)), metrics)
        self._returns[dones] = 0.0
        return True

    def _record(self, reward: float, world: int, metrics: Mapping[str, Any]) -> None:
        self.episode += 1
        row = {
            "timestep": self.num_timesteps,
            "episode": self.episode,
            "world": world,
            "reward": round(reward, 6),
            "total_cost": round(float(metrics["total_cost"]), 4),
            "holding_cost": round(float(metrics["holding_cost"]), 4),
            "lost_sales_cost": round(float(metrics["lost_sales_cost"]), 4),
            "ordering_cost": round(float(metrics["ordering_cost"]), 4),
            "fill_rate": round(float(metrics["fill_rate"]), 6),
            "worst_store_fill_rate": round(float(metrics["worst_store_fill_rate"]), 6),
            "floor_breaches": int(metrics["floor_breaches"]),
            "orders_per_pair_week": round(float(metrics["orders_per_pair_week"]), 6),
            "shock": metrics.get("shock") or "",
        }
        _append(self.path, HISTORY_COLUMNS, row)
        self.rows.append(row)
        metric_logger.info(metric_line(self.episode, row))
        for key in ("reward", "total_cost", "fill_rate", "worst_store_fill_rate"):
            self.logger.record(f"episode/{key}", row[key])


Evaluator = Callable[[BaseAlgorithm, VecNormalize | None], dict[str, float]]
"""Runs the policy on the validation slice; returns ``total_cost``, ``fill_rate`` ...."""


class ValidationCallback(BaseCallback):
    """Evaluate every ``eval_freq`` timesteps; keep the best model.

    A model is the new best when its mean raw cost is lower than the best so far and its
    fill rate is at least the best fill rate minus ``fill_rate_tolerance`` (plan 4.3's
    "lower cost at an equal or higher fill rate"). The first evaluation is always kept.

    Args:
        evaluate: Function running the validation episodes.
        eval_freq: Timesteps between evaluations.
        model_dir: Where ``best_model.zip`` and ``best_vecnormalize.pkl`` go.
        output_dir: Where ``evaluations.csv`` goes.
        fill_rate_tolerance: Allowed fill-rate drop for a new best.
    """

    def __init__(
        self,
        evaluate: Evaluator,
        *,
        eval_freq: int,
        model_dir: Path,
        output_dir: Path,
        fill_rate_tolerance: float,
    ) -> None:
        super().__init__()
        self.evaluate = evaluate
        self.eval_freq = eval_freq
        self.model_dir = model_dir
        self.csv_path = output_dir / EVALUATIONS_FILE
        self.state_path = output_dir / BEST_STATE_FILE
        self.tolerance = fill_rate_tolerance
        self.best: dict[str, float] | None = None
        self.n_evaluations = 0
        self._last = 0
        if self.state_path.is_file():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.best = state.get("best")
            self.n_evaluations = int(state.get("n_evaluations", 0))
            self._last = int(state.get("last_timestep", 0))

    @property
    def last_timestep(self) -> int:
        """Timestep of the latest evaluation (0 before the first)."""
        return self._last

    def is_better(self, result: Mapping[str, float]) -> bool:
        """Whether ``result`` beats the best evaluation so far."""
        if self.best is None:
            return True
        return (
            result["total_cost"] < self.best["total_cost"]
            and result["fill_rate"] >= self.best["fill_rate"] - self.tolerance
        )

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.eval_freq:
            self.run_evaluation()
        return True

    def run_evaluation(self) -> dict[str, float]:
        """Evaluate now, log it, and save the model if it is the best so far."""
        self._last = self.num_timesteps
        env = self.model.get_env()
        norm = env if isinstance(env, VecNormalize) else None
        result = self.evaluate(self.model, norm)
        self.n_evaluations += 1
        best = self.is_better(result)
        if best:
            self.best = dict(result)
            self.model_dir.mkdir(parents=True, exist_ok=True)
            self.model.save(self.model_dir / "best_model.zip")
            if norm is not None:
                norm.save(str(self.model_dir / "best_vecnormalize.pkl"))
        row = {
            "timestep": self.num_timesteps,
            "evaluation": self.n_evaluations,
            "total_cost": round(result["total_cost"], 4),
            "fill_rate": round(result["fill_rate"], 6),
            "worst_store_fill_rate": round(result["worst_store_fill_rate"], 6),
            "floor_breaches": result["floor_breaches"],
            "is_best": int(best),
        }
        _append(self.csv_path, EVALUATION_COLUMNS, row)
        self.state_path.write_text(
            json.dumps(
                {
                    "best": self.best,
                    "n_evaluations": self.n_evaluations,
                    "last_timestep": self._last,
                }
            ),
            encoding="utf-8",
        )
        metric_logger.info(
            eval_line(
                self.num_timesteps,
                result["total_cost"],
                result["fill_rate"],
                result["worst_store_fill_rate"],
            )
        )
        for key in ("total_cost", "fill_rate", "worst_store_fill_rate"):
            self.logger.record(f"validation/{key}", result[key])
        return result


COMPLETE_MARKER = "COMPLETE"
CHECKPOINT_PREFIX = "rl_model"
CHECKPOINT_PATTERN = re.compile(rf"^{CHECKPOINT_PREFIX}_([0-9]+)_steps\.zip$")


def checkpoint_paths(directory: Path, steps: int) -> dict[str, Path]:
    """Files of the checkpoint taken at ``steps``."""
    return {
        "model": directory / f"{CHECKPOINT_PREFIX}_{steps}_steps.zip",
        "vecnormalize": directory / f"{CHECKPOINT_PREFIX}_vecnormalize_{steps}_steps.pkl",
        "replay_buffer": directory / f"{CHECKPOINT_PREFIX}_replay_buffer_{steps}_steps.pkl",
        "outputs": directory / f"{CHECKPOINT_PREFIX}_outputs_{steps}_steps",
        "complete": directory / f"{CHECKPOINT_PREFIX}_outputs_{steps}_steps" / COMPLETE_MARKER,
    }


def list_checkpoints(directory: Path) -> list[int]:
    """Timesteps of the complete checkpoints in ``directory``, oldest first."""
    if not directory.is_dir():
        return []
    steps = []
    for path in directory.iterdir():
        match = CHECKPOINT_PATTERN.match(path.name)
        if match and checkpoint_paths(directory, int(match.group(1)))["complete"].is_file():
            steps.append(int(match.group(1)))
    return sorted(steps)


class ResumableCheckpointCallback(BaseCallback):
    """Save model, VecNormalize, the DQN replay buffer and the output CSVs.

    A checkpoint is complete once the ``COMPLETE`` marker in its ``outputs`` folder exists
    (written last), so a run interrupted mid-save resumes from the previous one.

    Args:
        directory: Checkpoint folder (``/opt/ml/checkpoints`` on SageMaker).
        save_freq: Timesteps between checkpoints.
        output_dir: The run's output folder, whose CSVs and state are copied.
        keep: Checkpoints to keep; older ones are deleted.
        save_replay_buffer: Whether to save the replay buffer (DQN).
    """

    def __init__(
        self,
        directory: Path,
        *,
        save_freq: int,
        output_dir: Path,
        keep: int,
        save_replay_buffer: bool = False,
    ) -> None:
        super().__init__()
        self.directory = directory
        self.save_freq = save_freq
        self.output_dir = output_dir
        self.keep = keep
        self.save_replay_buffer = save_replay_buffer
        self._last = 0

    def _init_callback(self) -> None:
        # The callback's own num_timesteps is only synced on the first step; a resumed
        # model already carries its count.
        self._last = self.model.num_timesteps

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last >= self.save_freq:
            self.save()
        return True

    def save(self) -> Path:
        """Write a checkpoint at the current timestep; returns the model file."""
        self._last = self.num_timesteps
        self.directory.mkdir(parents=True, exist_ok=True)
        paths = checkpoint_paths(self.directory, self.num_timesteps)
        self.model.save(paths["model"])
        env = self.model.get_env()
        if isinstance(env, VecNormalize):
            env.save(str(paths["vecnormalize"]))
        if self.save_replay_buffer and hasattr(self.model, "save_replay_buffer"):
            self.model.save_replay_buffer(paths["replay_buffer"])
        # A second save at the same timestep (the final save) replaces the first: drop
        # the marker before touching anything, so a crash mid-save never looks complete.
        paths["complete"].unlink(missing_ok=True)
        paths["outputs"].mkdir(exist_ok=True)
        for name in (HISTORY_FILE, EVALUATIONS_FILE, BEST_STATE_FILE):
            if (self.output_dir / name).is_file():
                shutil.copy2(self.output_dir / name, paths["outputs"] / name)
            else:
                (paths["outputs"] / name).unlink(missing_ok=True)
        staged = paths["complete"].with_suffix(".tmp")
        staged.write_text(f"{self.num_timesteps}\n", encoding="utf-8")
        os.replace(staged, paths["complete"])
        logger.info("checkpoint at %d timesteps in %s", self.num_timesteps, self.directory)
        self._prune()
        return paths["model"]

    def _prune(self) -> None:
        for steps in list_checkpoints(self.directory)[: -self.keep]:
            paths = checkpoint_paths(self.directory, steps)
            paths.pop("complete").unlink(missing_ok=True)  # first, so it reads as incomplete
            for path in paths.values():
                if path.is_dir():
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    path.unlink(missing_ok=True)


def restore_outputs(checkpoint_dir: Path, steps: int, output_dir: Path) -> None:
    """Copy a checkpoint's CSVs and state back to ``output_dir``, replacing newer rows."""
    source = checkpoint_paths(checkpoint_dir, steps)["outputs"]
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in (HISTORY_FILE, EVALUATIONS_FILE, BEST_STATE_FILE):
        target = output_dir / name
        if (source / name).is_file():
            shutil.copy2(source / name, target)
        else:
            target.unlink(missing_ok=True)
