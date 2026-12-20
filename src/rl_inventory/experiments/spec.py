"""Experiment files of a sweep folder (``configs/experiments/<sweep>/*.yaml``, ADR-045).

One file is one experiment: a named change from a base training config, run once per
seed. For example::

    name: lr-1e-3
    description: Why this change, from the diagnosis.
    base_config: configs/ppo.yaml
    seeds: [20261209, 20261210, 20261211]
    overrides:
      training.ppo.learning_rate: 1.0e-3

Every experiment of a sweep must use the same base config, seeds and step budget
(``total_timesteps``, optional), so runs differ only in their overrides and are paired by
seed. An experiment with no overrides is a control: the base config at the sweep's
budget, the fair reference when the budget is shorter than the base config's.

Overrides may not touch what the comparison holds fixed: the seed (set by ``seeds``), the
step budget (set by ``total_timesteps``), the data and sample, the validation slice, the
holdout evaluation or the SageMaker settings.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeInt,
    PositiveInt,
    ValidationError,
    field_validator,
)

from rl_inventory.aws.training_job import hyperparameter_text, resolve_training_config
from rl_inventory.config import Config, ConfigError

logger = logging.getLogger(__name__)

NAME_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,16}[a-z0-9])?$")
"""Lowercase letters, digits and inner hyphens, at most 18 characters (job-name safe)."""
MAX_SEEDS = 9
"""Seeds per experiment; the job name holds the seed's index as one digit."""
SWEEP_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,10}[a-z0-9])?$")
"""A sweep folder name: at most 12 job-name-safe characters."""
FIXED_PREFIXES = (
    "seed",
    "training.seed",
    "training.total_timesteps",
    "training.evaluation.",
    "data.",
    "demand.",
    "evaluation.",
    "sagemaker.",
    "experiments.",
)
"""Override paths an experiment may not change: the comparison holds them fixed."""


class ExperimentError(ValueError):
    """Raised when an experiment file or sweep folder is invalid."""


class ExperimentSpec(BaseModel):
    """One experiment file.

    Attributes:
        name: Short id, also used in job names and tags.
        description: The change and why the diagnosis suggests it.
        base_config: Training config the overrides apply to (``configs/ppo.yaml``).
        seeds: Training seeds; one job per seed.
        overrides: Dotted config paths and their new values; empty for a control run
            (the base config unchanged).
        total_timesteps: Shared step budget of the sweep, or None for the base config's.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    description: str = Field(min_length=1)
    base_config: Path
    seeds: tuple[NonNegativeInt, ...] = Field(min_length=1)
    overrides: dict[str, Any] = Field(default_factory=dict)
    total_timesteps: PositiveInt | None = None
    """Step budget for every run of the sweep; None keeps the base config's. Every
    experiment of a sweep must give the same value, so runs stay comparable."""

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        if not NAME_PATTERN.match(value):
            msg = f"name {value!r} must be 1-18 lowercase letters, digits or inner hyphens"
            raise ValueError(msg)
        return value

    @field_validator("seeds")
    @classmethod
    def _check_seeds(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if len(set(value)) != len(value):
            msg = "seeds must be distinct"
            raise ValueError(msg)
        if len(value) > MAX_SEEDS:
            msg = f"at most {MAX_SEEDS} seeds per experiment"
            raise ValueError(msg)
        return value

    @field_validator("overrides")
    @classmethod
    def _check_overrides(cls, value: dict[str, Any]) -> dict[str, Any]:
        for path in value:
            if any(path == p or path.startswith(p) for p in FIXED_PREFIXES):
                msg = f"override {path!r} changes a setting the comparison holds fixed"
                raise ValueError(msg)
        return value

    def settings(self) -> list[str]:
        """The overrides (and the budget) as ``path=value`` strings for ``aws train --set``."""
        out = [f"{path}={hyperparameter_text(v)}" for path, v in self.overrides.items()]
        if self.total_timesteps is not None:
            out.append(f"training.total_timesteps={self.total_timesteps}")
        return out

    def seed_settings(self, seed: int) -> list[str]:
        """:meth:`settings` plus the training seed."""
        return [*self.settings(), f"training.seed={seed}"]


def parse_experiment(data: Mapping[str, Any], source: str = "<experiment>") -> ExperimentSpec:
    """Validate one experiment's fields.

    Raises:
        ExperimentError: If a field is missing or invalid.
    """
    try:
        return ExperimentSpec.model_validate(dict(data))
    except ValidationError as exc:
        msg = f"{source}: {exc}"
        raise ExperimentError(msg) from exc


def resolved_config(spec: ExperimentSpec, seed: int | None = None) -> Config:
    """The training config of one run: base config, overrides and seed.

    Raises:
        ExperimentError: If the overrides do not apply or give an invalid config.
    """
    seed = spec.seeds[0] if seed is None else seed
    try:
        config, _ = resolve_training_config(spec.base_config, spec.seed_settings(seed))
    except (ConfigError, ValidationError, ValueError, FileNotFoundError) as exc:
        msg = f"experiment {spec.name}: the overrides do not give a valid config: {exc}"
        raise ExperimentError(msg) from exc
    return config


def load_experiment(path: Path, *, check: bool = True) -> ExperimentSpec:
    """Read and validate one experiment file.

    Args:
        path: The YAML file.
        check: Also build the resolved config, so a bad override fails here.

    Raises:
        ExperimentError: If the file cannot be read or is invalid.
    """
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        msg = f"cannot read experiment file {path}: {exc}"
        raise ExperimentError(msg) from exc
    if not isinstance(data, dict):
        msg = f"{path}: an experiment file must be a YAML mapping"
        raise ExperimentError(msg)
    spec = parse_experiment(data, str(path))
    if check:
        resolved_config(spec)
    return spec


def sweep_name(folder: Path) -> str:
    """The sweep id: the folder's name, checked to be job-name safe.

    Raises:
        ExperimentError: If the name is not 1-12 lowercase letters, digits or hyphens.
    """
    name = folder.resolve().name
    if not SWEEP_PATTERN.match(name):
        msg = f"sweep folder name {name!r} must be 1-12 lowercase letters, digits or hyphens"
        raise ExperimentError(msg)
    return name


def check_sweep(specs: Sequence[ExperimentSpec], max_runs: int) -> None:
    """Checks across the experiments of one sweep.

    Raises:
        ExperimentError: On too many experiments, a repeated name, or experiments that do
            not share the base config and seeds.
    """
    if not specs:
        msg = "the sweep folder has no experiment files (*.yaml)"
        raise ExperimentError(msg)
    if len(specs) > max_runs:
        msg = f"{len(specs)} experiments; a sweep holds at most {max_runs}"
        raise ExperimentError(msg)
    names = [s.name for s in specs]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        msg = f"experiment names repeat: {', '.join(repeated)}"
        raise ExperimentError(msg)
    first = specs[0]
    for spec in specs[1:]:
        if (
            spec.base_config != first.base_config
            or spec.seeds != first.seeds
            or spec.total_timesteps != first.total_timesteps
        ):
            msg = (
                f"experiment {spec.name} differs from {first.name} in base_config, seeds or "
                "total_timesteps; every experiment of a sweep must share all three"
            )
            raise ExperimentError(msg)


def load_sweep(folder: Path, max_runs: int, *, check: bool = True) -> list[ExperimentSpec]:
    """Every experiment file in ``folder``, sorted by name, validated.

    Raises:
        ExperimentError: If the folder or a file is invalid.
    """
    if not folder.is_dir():
        msg = f"sweep folder {folder} not found"
        raise ExperimentError(msg)
    sweep_name(folder)
    specs = [load_experiment(p, check=check) for p in sorted(folder.glob("*.yaml"))]
    specs.sort(key=lambda s: s.name)
    check_sweep(specs, max_runs)
    logger.info("sweep %s: %d experiment(s)", folder.name, len(specs))
    return specs
