"""Typed configuration for the replenishment model (plan Sections 2.3 to 2.7).

The models here define structure and validation only. Every value comes from
``configs/base.yaml``, optionally overlaid by an override YAML and then by dotted
``key.path=value`` overrides, in that order. Nothing in this module holds a default
for a modelling assumption.
"""

from __future__ import annotations

import copy
import datetime as dt
import logging
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, model_validator

logger = logging.getLogger(__name__)

BASE_CONFIG_ENV_VAR = "RL_INVENTORY_BASE_CONFIG"
BASE_CONFIG_RELATIVE_PATH = Path("configs") / "base.yaml"
ALLOWED_GOODWILL_BETAS = frozenset({0.0, 0.5, 1.0})
"""Goodwill multiples the plan evaluates (Section 2.7: report beta = 0, 0.5 and 1)."""


class ConfigError(ValueError):
    """Raised when configuration files or overrides cannot be read or applied."""


class _Frozen(BaseModel):
    """Base model: immutable, and unknown keys are an error (catches override typos)."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class RewardConfig(_Frozen):
    """Optional training-only reward shaping (ADR-044); 0 turns a term off.

    Evaluation and validation always use the raw plan 2.6 cost.
    """

    floor_breach_penalty: float = Field(
        ge=0, description="Per unit served below the store floor, as a multiple of price."
    )
    excess_cover_penalty: float = Field(
        ge=0, description="Per unit-day above excess_cover_days of cover, multiple of price."
    )
    excess_cover_days: float = Field(gt=0, description="Cover threshold, days of mean demand.")


class CostConfig(_Frozen):
    """Reward cost parameters (plan Sections 2.6 and 2.7)."""

    holding_rate: float = Field(ge=0, le=1, description="Holding cost per year, share of cost.")
    gross_margin: float = Field(gt=0, lt=1, description="Margin as a share of price.")
    goodwill_beta: float = Field(description="Goodwill penalty as a multiple of unit margin.")
    goodwill_beta_grid: tuple[float, ...] = Field(min_length=1)
    fixed_order_cost: float | None = Field(
        ge=0, description="K per order placed; None until calibrated."
    )
    fixed_order_cost_target_orders_per_week: float = Field(gt=0)
    fixed_order_cost_stress_multipliers: tuple[float, ...] = Field(
        min_length=1, description="Multiples of the calibrated K for stress runs."
    )
    days_per_year: PositiveInt

    @model_validator(mode="after")
    def _check_betas(self) -> CostConfig:
        betas = (self.goodwill_beta, *self.goodwill_beta_grid)
        bad = sorted({b for b in betas if b not in ALLOWED_GOODWILL_BETAS})
        if bad:
            allowed = sorted(ALLOWED_GOODWILL_BETAS)
            msg = f"goodwill beta must be one of {allowed}; got {bad}"
            raise ValueError(msg)
        return self

    @property
    def unit_cost_ratio(self) -> float:
        """Unit cost as a share of price, ``1 - gross_margin`` (0.76 in the base case)."""
        return 1.0 - self.gross_margin

    @model_validator(mode="after")
    def _check_stress(self) -> CostConfig:
        if any(m <= 0 for m in self.fixed_order_cost_stress_multipliers):
            msg = "fixed_order_cost_stress_multipliers must be positive"
            raise ValueError(msg)
        return self

    @property
    def is_order_cost_calibrated(self) -> bool:
        """Whether the fixed order cost K has been set."""
        return self.fixed_order_cost is not None


class LeadTimeConfig(_Frozen):
    """Store lead-time distribution (plan Section 2.7)."""

    base_days: PositiveInt
    late_rate: float = Field(ge=0, le=1)
    late_delay_min_days: NonNegativeInt
    late_delay_max_days: NonNegativeInt

    @model_validator(mode="after")
    def _check_delay_range(self) -> LeadTimeConfig:
        if self.late_delay_min_days > self.late_delay_max_days:
            msg = "late_delay_min_days must not exceed late_delay_max_days"
            raise ValueError(msg)
        return self


class WarehouseConfig(_Frozen):
    """Warehouse supply (plan Section 2.7)."""

    fill_rate: float = Field(gt=0, le=1)


class SmoothingConfig(_Frozen):
    """Supplier order smoothing rule (plan Section 2.4)."""

    cap: float = Field(ge=0, description="Max relative change in a rolling order total.")
    window_days: PositiveInt
    enabled: bool
    warmup_days: PositiveInt = Field(description="Days of order history before the cap applies.")

    @model_validator(mode="after")
    def _check_warmup(self) -> SmoothingConfig:
        # The band compares today's window with the one before, so it needs
        # 2 * window_days - 1 earlier days.
        if self.warmup_days < 2 * self.window_days - 1:
            msg = "smoothing.warmup_days must be at least 2 * window_days - 1"
            raise ValueError(msg)
        return self


FloatRange = tuple[float, float]
IntRange = tuple[NonNegativeInt, NonNegativeInt]


def _check_range(name: str, bounds: tuple[float, float], low: float, high: float) -> None:
    lo, hi = bounds
    if not low <= lo <= hi <= high:
        msg = f"{name} must satisfy {low} <= low <= high <= {high}, got {list(bounds)}"
        raise ValueError(msg)


class RecordNoiseConfig(_Frozen):
    """Inventory record errors seen by the observation (plan Section 5, data quality)."""

    enabled: bool
    probability: float = Field(ge=0, le=1)
    max_relative_error: float = Field(ge=0, le=1)


class ObservationConfig(_Frozen):
    """State features (plan Section 2.2)."""

    demand_windows: tuple[PositiveInt, ...] = Field(min_length=1)
    on_time_window_days: PositiveInt
    scaled_clip: float = Field(gt=0)
    price_change_clip: float = Field(gt=0)


class RandomizationConfig(_Frozen):
    """Per-episode domain randomization ranges (plan Sections 2.7 and 4.2)."""

    enabled: bool
    late_rate: FloatRange
    late_delay_max_days: IntRange
    warehouse_fill_rate: FloatRange
    demand_noise: FloatRange
    holding_rate: FloatRange
    gross_margin: FloatRange

    @model_validator(mode="after")
    def _check(self) -> RandomizationConfig:
        _check_range("randomization.late_rate", self.late_rate, 0.0, 1.0)
        _check_range("randomization.late_delay_max_days", self.late_delay_max_days, 0, 365)
        _check_range("randomization.warehouse_fill_rate", self.warehouse_fill_rate, 1e-9, 1.0)
        _check_range("randomization.demand_noise", self.demand_noise, 0.0, 100.0)
        _check_range("randomization.holding_rate", self.holding_rate, 0.0, 1.0)
        _check_range("randomization.gross_margin", self.gross_margin, 1e-9, 1 - 1e-9)
        return self


class ShockConfig(_Frozen):
    """Injected demand jumps and drops (plan Section 4.2)."""

    probability: float = Field(ge=0, le=1)
    jump_multiplier: FloatRange
    drop_multiplier: FloatRange
    duration_days: IntRange

    @model_validator(mode="after")
    def _check(self) -> ShockConfig:
        _check_range("shocks.jump_multiplier", self.jump_multiplier, 1.0, 100.0)
        _check_range("shocks.drop_multiplier", self.drop_multiplier, 0.0, 1.0)
        _check_range("shocks.duration_days", self.duration_days, 1, 10_000)
        return self


class EnvConfig(_Frozen):
    """Simulator and action-space settings (plan Sections 2.1 to 2.5, 4.2 and 5)."""

    floor: float = Field(ge=0, le=1, description="Per-store fill-rate floor.")
    floor_report_grid: tuple[float, ...] = Field(min_length=1)
    max_days_of_cover: PositiveInt
    episode_length: PositiveInt
    spoilage: bool
    transit_slots: PositiveInt = Field(
        description="In-transit pipeline length and observation slots (fixed per model)."
    )
    lead_time: LeadTimeConfig
    warehouse: WarehouseConfig
    smoothing: SmoothingConfig
    initial_cover_days: float = Field(ge=0)
    record_noise: RecordNoiseConfig
    observation: ObservationConfig
    randomization: RandomizationConfig
    shocks: ShockConfig

    @model_validator(mode="after")
    def _check_floor_grid(self) -> EnvConfig:
        if any(not 0 <= f <= 1 for f in self.floor_report_grid):
            msg = "floor_report_grid values must lie in [0, 1]"
            raise ValueError(msg)
        if self.randomization.late_delay_max_days[0] < self.lead_time.late_delay_min_days:
            msg = "randomization.late_delay_max_days must not start below late_delay_min_days"
            raise ValueError(msg)
        if self.transit_slots < self.max_lead_time_days:
            msg = (
                f"env.transit_slots ({self.transit_slots}) is shorter than the longest lead "
                f"time ({self.max_lead_time_days} days)"
            )
            raise ValueError(msg)
        return self

    @property
    def n_actions(self) -> int:
        """Number of discrete days-of-cover choices, ``max_days_of_cover + 1``."""
        return self.max_days_of_cover + 1

    @property
    def max_lead_time_days(self) -> int:
        """Longest lead time this config can produce; ``transit_slots`` must cover it."""
        delay = max(self.lead_time.late_delay_max_days, self.randomization.late_delay_max_days[1])
        return self.lead_time.base_days + delay


class RLConfig(_Frozen):
    """Learning objective settings (plan Section 2.6)."""

    gamma: float = Field(gt=0, le=1)


class KaggleConfig(_Frozen):
    """Source of the raw M5 files (plan Section 1.3)."""

    competition: str = Field(min_length=1)
    files: tuple[str, ...] = Field(min_length=1)

    @property
    def rules_url(self) -> str:
        """Page where the competition rules must be accepted before downloading."""
        return f"https://www.kaggle.com/competitions/{self.competition}/rules"


class SplitConfig(_Frozen):
    """Train and holdout date ranges, both inclusive (plan Section 4.1, step 4)."""

    train_start: dt.date
    train_end: dt.date
    holdout_start: dt.date
    holdout_end: dt.date

    @model_validator(mode="after")
    def _check_order(self) -> SplitConfig:
        if self.train_start > self.train_end:
            msg = "split.train_start must not be after split.train_end"
            raise ValueError(msg)
        if self.holdout_start > self.holdout_end:
            msg = "split.holdout_start must not be after split.holdout_end"
            raise ValueError(msg)
        if self.train_end >= self.holdout_start:
            msg = (
                f"train and holdout overlap: train ends {self.train_end}, "
                f"holdout starts {self.holdout_start}"
            )
            raise ValueError(msg)
        return self

    @property
    def train_days(self) -> int:
        """Number of calendar days in the training window."""
        return (self.train_end - self.train_start).days + 1

    @property
    def holdout_days(self) -> int:
        """Number of calendar days in the holdout window."""
        return (self.holdout_end - self.holdout_start).days + 1


class SampleConfig(_Frozen):
    """Stratified item sample by category x velocity segment (plan Section 4.1)."""

    mode: Literal["smoke", "sample", "full"]
    n_items_per_stratum: PositiveInt
    smoke_items_per_stratum: PositiveInt
    seed: NonNegativeInt
    velocity_thresholds: tuple[float, float] | None = Field(
        description="(slow_max, medium_max) mean daily units; None = terciles of non-zero items."
    )
    min_on_sale_days: NonNegativeInt = Field(
        description=(
            "Keep only items on sale at every store for at least this many days at the end "
            "of the training window; 0 keeps every item."
        )
    )

    @model_validator(mode="after")
    def _check_thresholds(self) -> SampleConfig:
        if self.velocity_thresholds is not None:
            low, high = self.velocity_thresholds
            if not 0 <= low < high:
                msg = "velocity_thresholds must satisfy 0 <= slow_max < medium_max"
                raise ValueError(msg)
        return self

    @property
    def items_per_stratum(self) -> int | None:
        """Items drawn per stratum for the active mode; None means every item (full)."""
        if self.mode == "full":
            return None
        if self.mode == "smoke":
            return self.smoke_items_per_stratum
        return self.n_items_per_stratum


class DataConfig(_Frozen):
    """Data download, preparation and splitting settings (plan Sections 1.3, 2.2, 4.1)."""

    raw_dir: Path
    processed_dir: Path
    kaggle: KaggleConfig
    split: SplitConfig
    price_change_window_weeks: PositiveInt
    supplier_level: Literal["dept_id", "cat_id"] = Field(
        description="Hierarchy level used as the supplier (M5 has no supplier data)."
    )
    sample: SampleConfig

    @property
    def holdout_days(self) -> int:
        """Length of the holdout window in days (365 in the base case)."""
        return self.split.holdout_days


class CensoringConfig(_Frozen):
    """Stockout detection on zero-sales runs (plan Sections 1.4 and 4.1, step 1)."""

    p_threshold: float = Field(gt=0, lt=1, description="Flag a run when exp(-lambda r) < this.")
    sensitivity_thresholds: tuple[float, ...] = Field(min_length=1)
    lookback_days: PositiveInt
    min_history_days: PositiveInt
    min_rate: float = Field(ge=0, description="Rate below which runs are intermittent.")

    @model_validator(mode="after")
    def _check(self) -> CensoringConfig:
        if any(not 0 < p < 1 for p in self.sensitivity_thresholds):
            msg = "censoring.sensitivity_thresholds values must lie in (0, 1)"
            raise ValueError(msg)
        if self.min_history_days > self.lookback_days:
            msg = "censoring.min_history_days must not exceed lookback_days"
            raise ValueError(msg)
        return self


class ForecastConfig(_Frozen):
    """Global LightGBM demand model and its dispersion (plan Section 4.1, step 2)."""

    rolling_windows: tuple[PositiveInt, ...] = Field(min_length=1)
    tweedie_variance_power: float = Field(gt=1, lt=2)
    num_boost_round: PositiveInt
    learning_rate: float = Field(gt=0, le=1)
    num_leaves: int = Field(ge=2)
    min_data_in_leaf: PositiveInt
    feature_fraction: float = Field(gt=0, le=1)
    lambda_l2: float = Field(ge=0)
    num_threads: NonNegativeInt
    dispersion_min: float = Field(ge=0)
    dispersion_max: float = Field(gt=0)
    mu_floor: float = Field(gt=0)
    quantiles: tuple[float, float, float]
    seasonal_lag_days: PositiveInt

    @model_validator(mode="after")
    def _check(self) -> ForecastConfig:
        if self.dispersion_min > self.dispersion_max:
            msg = "forecast.dispersion_min must not exceed dispersion_max"
            raise ValueError(msg)
        low, mid, high = self.quantiles
        if not 0 < low < mid < high < 1:
            msg = "forecast.quantiles must be increasing and inside (0, 1)"
            raise ValueError(msg)
        return self

    @property
    def interval(self) -> tuple[float, float]:
        """Lower and upper quantile of the prediction interval (0.1 and 0.9: 80%)."""
        return self.quantiles[0], self.quantiles[2]


class GateAConfig(_Frozen):
    """Gate A: simulated demand must match held-out de-censored demand (plan Section 8)."""

    n_paths: PositiveInt
    weekly_mape_max: float = Field(gt=0)
    ks_max: float = Field(gt=0, le=1)
    snap_uplift_abs_diff_max: float = Field(gt=0)
    snap_categories: tuple[str, ...]


class DemandConfig(_Frozen):
    """De-censoring, demand model and Gate A settings (plan Sections 1.4, 4.1, 8)."""

    results_dir: Path
    censoring: CensoringConfig
    forecast: ForecastConfig
    gate_a: GateAConfig


class GridConfig(_Frozen):
    """An inclusive grid ``start, start + step, ..., stop`` in days of cover."""

    start: float = Field(ge=0)
    stop: float = Field(ge=0)
    step: float = Field(gt=0)

    @model_validator(mode="after")
    def _check_order(self) -> GridConfig:
        if self.stop < self.start:
            msg = "grid stop must not be below start"
            raise ValueError(msg)
        return self

    def values(self) -> tuple[float, ...]:
        """The grid points, rounded to 9 decimals so float steps land on round numbers."""
        n = round((self.stop - self.start) / self.step + 1e-9)
        return tuple(round(self.start + i * self.step, 9) for i in range(n + 1))


class BaseStockGrid(_Frozen):
    """Order-up-to levels ``S = z * mu`` searched for base-stock."""

    target_days: GridConfig


class SsGrid(_Frozen):
    """Reorder points ``s`` and order-up-to levels ``S`` searched for (s,S), with s < S."""

    reorder_days: GridConfig
    target_days: GridConfig


class CappedBaseStockGrid(_Frozen):
    """Order-up-to levels and order caps ``r = c * mu`` searched for capped base-stock."""

    target_days: GridConfig
    cap_days: GridConfig


class TuningConfig(_Frozen):
    """Per-pair search of the baseline parameters (plan Section 3.4)."""

    n_years: PositiveInt = Field(description="Simulated years per candidate.")
    horizon_days: PositiveInt = Field(description="Days per simulated year.")
    n_jobs: int = Field(description="joblib workers; -1 = all cores.")
    chunk_slots: PositiveInt = Field(description="Most simulated slots per joblib task.")
    base_stock: BaseStockGrid
    ss: SsGrid
    capped_base_stock: CappedBaseStockGrid

    @model_validator(mode="after")
    def _check_jobs(self) -> TuningConfig:
        if self.n_jobs == 0 or self.n_jobs < -1:
            msg = "n_jobs must be -1 or a positive number of workers"
            raise ValueError(msg)
        return self


class CalibrationConfig(_Frozen):
    """Bisection for the fixed order cost K (plan Section 2.7)."""

    tolerance_orders_per_week: float = Field(gt=0)
    k_bounds: tuple[float, float]
    max_iterations: PositiveInt

    @model_validator(mode="after")
    def _check_bounds(self) -> CalibrationConfig:
        lo, hi = self.k_bounds
        if not 0 < lo < hi:
            msg = "k_bounds must satisfy 0 < low < high"
            raise ValueError(msg)
        return self


class BaselinesConfig(_Frozen):
    """Baseline policies, their tuning and the K calibration (plan Sections 2.7, 3.4)."""

    results_dir: Path
    calibrated_path: Path
    newsvendor_max_ratio: float = Field(gt=0, lt=1)
    tuning: TuningConfig
    calibration: CalibrationConfig


class ShockDetectionConfig(_Frozen):
    """Shock detector and fallback switch (plan Sections 4.4 and 4.5)."""

    interval: float = Field(gt=0, lt=1, description="Central forecast interval.")
    trigger_days: PositiveInt = Field(description="N days outside the interval.")
    recovery_days: PositiveInt = Field(description="M normal days to switch back.")
    stale_after_days: NonNegativeInt


class StressConfig(_Frozen):
    """One-at-a-time stress scenarios from the base case (plan Section 2.7)."""

    holding_rate: tuple[float, ...]
    gross_margin: tuple[float, ...]
    late_rate: tuple[float, ...]
    base_lead_days: tuple[PositiveInt, ...]
    warehouse_fill_rate: tuple[float, ...]
    smoothing_cap: tuple[float | None, ...] = Field(description="None = no cap.")
    shock_probability: float = Field(gt=0, le=1)
    h4_warehouse_fill_rate: float = Field(gt=0, le=1)

    @model_validator(mode="after")
    def _check(self) -> StressConfig:
        shares = (*self.holding_rate, *self.late_rate)
        if any(not 0 <= v <= 1 for v in shares):
            msg = "stress holding_rate and late_rate values must lie in [0, 1]"
            raise ValueError(msg)
        if any(not 0 < v < 1 for v in self.gross_margin):
            msg = "stress gross_margin values must lie in (0, 1)"
            raise ValueError(msg)
        if any(not 0 < v <= 1 for v in self.warehouse_fill_rate):
            msg = "stress warehouse_fill_rate values must lie in (0, 1]"
            raise ValueError(msg)
        if any(v is not None and v < 0 for v in self.smoothing_cap):
            msg = "stress smoothing_cap values must be non-negative"
            raise ValueError(msg)
        return self


class ExplainConfig(_Frozen):
    """Permutation importance of the observation features (plan Section 5)."""

    n_states: PositiveInt
    n_repeats: PositiveInt
    top_k: PositiveInt


class DiagnosticsConfig(_Frozen):
    """Thresholds of the summary's strengths and weaknesses."""

    min_entropy_bits: float = Field(ge=0)
    max_top_action_share: float = Field(gt=0, le=1)
    max_share_at_max_k: float = Field(ge=0, le=1)
    hoarding_days_of_cover: float = Field(gt=0)


class HypothesesConfig(_Frozen):
    """Settings of the plan Section 7 hypothesis checks."""

    h2_uniform_tolerance_pp: float = Field(ge=0)


EVALUATION_POLICIES = ("base_stock", "ss", "capped_base_stock", "newsvendor")
"""Baselines ``evaluation.baselines`` may name (plan Section 3.4)."""


class EvaluationConfig(_Frozen):
    """Holdout evaluation, stress tests and Gate B (plan Sections 4.3 to 4.5 and 7)."""

    results_dir: Path
    replications: PositiveInt
    confidence: float = Field(gt=0, lt=1)
    baselines: tuple[str, ...] = Field(min_length=1)
    fill_rate_tolerance: float = Field(ge=0, le=1)
    shock_detection: ShockDetectionConfig
    stress: StressConfig
    explain: ExplainConfig
    diagnostics: DiagnosticsConfig
    hypotheses: HypothesesConfig

    @model_validator(mode="after")
    def _check_baselines(self) -> EvaluationConfig:
        unknown = sorted(set(self.baselines) - set(EVALUATION_POLICIES))
        if unknown or len(set(self.baselines)) != len(self.baselines):
            msg = f"evaluation.baselines must be distinct names from {EVALUATION_POLICIES}"
            raise ValueError(msg)
        return self


Schedule = Literal["constant", "linear"]


class PPOConfig(_Frozen):
    """PPO hyperparameters (plan 3.3); the discount is ``rl.gamma``."""

    learning_rate: float = Field(gt=0, le=1)
    learning_rate_schedule: Schedule = Field(description="linear decays to 0 at the end.")
    gae_lambda: float = Field(gt=0, le=1)
    n_steps: PositiveInt = Field(description="Steps collected per slot per update.")
    batch_size: PositiveInt
    n_epochs: PositiveInt
    clip_range: float = Field(gt=0, lt=1)
    ent_coef: float = Field(ge=0)
    vf_coef: float = Field(ge=0)
    max_grad_norm: float = Field(gt=0)
    target_kl: float | None = Field(gt=0)
    net_arch_pi: tuple[PositiveInt, ...] = Field(min_length=1, description="Actor layers.")
    net_arch_vf: tuple[PositiveInt, ...] = Field(min_length=1, description="Critic layers.")


class DQNConfig(_Frozen):
    """DQN hyperparameters, the backup of plan 3.2; the discount is ``rl.gamma``."""

    learning_rate: float = Field(gt=0, le=1)
    learning_rate_schedule: Schedule
    exploration_initial_eps: float = Field(ge=0, le=1)
    exploration_final_eps: float = Field(ge=0, le=1)
    exploration_fraction: float = Field(gt=0, le=1)
    buffer_size: PositiveInt
    learning_starts: NonNegativeInt
    batch_size: PositiveInt
    train_freq: PositiveInt
    gradient_steps: PositiveInt
    target_update_interval: PositiveInt
    net_arch: tuple[PositiveInt, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_eps(self) -> DQNConfig:
        if self.exploration_final_eps > self.exploration_initial_eps:
            msg = "exploration_final_eps must not exceed exploration_initial_eps"
            raise ValueError(msg)
        return self


class WorldSettings(_Frozen):
    """Layout of the shared-policy VecEnv (plan 3.3, 4.2)."""

    n_worlds: PositiveInt
    items_per_world: PositiveInt | None = Field(description="None = every item.")
    normalize_observations: bool = Field(description="VecNormalize on observations only.")
    clip_observations: float = Field(gt=0)


class TrainingEvaluationConfig(_Frozen):
    """Periodic evaluation on the end of the training window (never the holdout)."""

    validation_days: PositiveInt = Field(description="Days cut from the end of training.")
    eval_freq_timesteps: PositiveInt
    n_episodes: PositiveInt
    fill_rate_tolerance: float = Field(ge=0, le=1)


class TrainingConfig(_Frozen):
    """RL training run (plan Sections 3.2, 3.3 and 4.2); from ``configs/ppo.yaml``."""

    algo: Literal["ppo", "dqn"]
    total_timesteps: PositiveInt
    seed: NonNegativeInt | None = Field(description="None = the top-level seed.")
    device: Literal["cpu", "cuda", "auto"]
    demand_source: Literal["model", "replay"]
    checkpoint_freq_timesteps: PositiveInt
    keep_checkpoints: PositiveInt
    run_dir: Path = Field(description="Local default for model, output and checkpoints.")
    figures_dir: Path
    plot_rolling_window: PositiveInt
    ppo: PPOConfig
    dqn: DQNConfig
    world: WorldSettings
    evaluation: TrainingEvaluationConfig


class EndpointSettings(_Frozen):
    """Real-time endpoint of ``rl-inventory aws deploy-eval`` (brief Step 3)."""

    instance_type: str = Field(pattern=r"^ml\.[a-z0-9]+\.[a-z0-9]+$")
    initial_instance_count: int = Field(ge=1, le=1, description="One instance; it is deleted.")
    framework_version: str = Field(pattern=r"^[0-9]+\.[0-9]+(\.[0-9]+)?$")
    py_version: str = Field(pattern=r"^py3[0-9]+$")
    startup_timeout_seconds: int = Field(ge=60, le=3600)
    eval_samples: PositiveInt
    eval_batch_size: PositiveInt
    eval_stale_share: float = Field(ge=0, le=1)
    results_dir: Path


class SageMakerConfig(_Frozen):
    """SageMaker training job settings for ``rl-inventory aws train`` (docs/aws.md)."""

    instance_type: str = Field(pattern=r"^ml\.[a-z0-9]+\.[a-z0-9]+$")
    instance_count: int = Field(ge=1, le=1, description="Single-process SB3 training.")
    use_spot_instances: bool
    max_run_seconds: PositiveInt = Field(le=2_419_200, description="SageMaker cap: 28 days.")
    max_wait_seconds: PositiveInt = Field(le=2_419_200)
    volume_size_gb: PositiveInt
    framework_version: str = Field(pattern=r"^[0-9]+\.[0-9]+(\.[0-9]+)?$")
    py_version: str = Field(pattern=r"^py3[0-9]+$")
    image_account: str = Field(pattern=r"^[0-9]{12}$")
    image_repository: str = Field(min_length=1)
    image_tag: str = Field(min_length=1)
    metrics_period_seconds: PositiveInt
    results_dir: Path
    endpoint: EndpointSettings

    @model_validator(mode="after")
    def _check(self) -> SageMakerConfig:
        if self.use_spot_instances and self.max_wait_seconds < self.max_run_seconds:
            msg = "sagemaker.max_wait_seconds must be at least max_run_seconds with spot"
            raise ValueError(msg)
        if not self.image_tag.startswith(self.framework_version):
            msg = "sagemaker.image_tag must start with sagemaker.framework_version"
            raise ValueError(msg)
        return self

    def image_uri(self, region: str) -> str:
        """The training image in ``region``."""
        return (
            f"{self.image_account}.dkr.ecr.{region}.amazonaws.com/"
            f"{self.image_repository}:{self.image_tag}"
        )

    @property
    def python_version(self) -> str:
        """``py312`` as ``3.12``."""
        digits = self.py_version[2:]
        return f"{digits[0]}.{digits[1:]}"


class ExperimentsConfig(_Frozen):
    """Hyperparameter sweeps: ``rl-inventory aws sweep`` and ``experiments compare``."""

    results_dir: Path = Field(description="comparison.md goes to <results_dir>/<sweep>/.")
    max_runs: PositiveInt = Field(description="Most experiment files in one sweep folder.")
    max_parallel: PositiveInt = Field(description="Most sweep jobs running at once.")
    poll_seconds: PositiveInt = Field(description="Wait between checks for a free job slot.")
    rolling_window: PositiveInt = Field(description="Episodes in the reward curve's mean.")


class ReportConfig(_Frozen):
    """The implementation report of ``rl-inventory report build`` (configs/report.yaml).

    The run folders come from the other sections: ``evaluation.results_dir``,
    ``sagemaker.results_dir``, ``sagemaker.endpoint.results_dir`` and
    ``experiments.results_dir``.
    """

    template: Path = Field(description="The Jinja2 template, e.g. docs/report/report.md.j2.")
    out_dir: Path = Field(description="report.md, report.docx and figures/ go here.")
    run_id: str = Field(
        min_length=1, description="The evaluated job: results/eval, training and endpoint."
    )
    sweep_dir: Path | None = Field(
        default=None, description="Round-2 experiment files; its comparison.json is read."
    )
    after_run_id: str | None = Field(
        default=None, description="The round-2 winner's evaluation, when there is one."
    )
    sources: Path | None = Field(
        default=None, description="Allowed reference list for scripts/check_citations.py."
    )
    aws_inputs: bool = Field(
        default=True,
        description="Read the SageMaker job summary, CloudWatch metrics and endpoint test; "
        "false for a local run (make reproduce-local), whose report leaves those parts out.",
    )


class Config(_Frozen):
    """Root configuration."""

    seed: NonNegativeInt
    costs: CostConfig
    reward: RewardConfig | None = Field(
        default=None,
        description="Training-only shaping (ADR-044); None = off, as in configs saved "
        "with models trained before the section existed.",
    )
    env: EnvConfig
    rl: RLConfig
    data: DataConfig
    demand: DemandConfig
    baselines: BaselinesConfig
    evaluation: EvaluationConfig
    training: TrainingConfig | None = Field(
        default=None, description="Set by configs/ppo.yaml or configs/smoke.yaml."
    )
    sagemaker: SageMakerConfig | None = Field(
        default=None, description="SageMaker training job settings (configs/base.yaml)."
    )
    experiments: ExperimentsConfig | None = Field(
        default=None, description="Sweep settings (configs/base.yaml); None in saved model configs."
    )
    report: ReportConfig | None = Field(
        default=None, description="Set by configs/report.yaml for `rl-inventory report build`."
    )

    @model_validator(mode="after")
    def _check_on_sale_days(self) -> Config:
        days = self.data.sample.min_on_sale_days
        if days == 0:
            return self
        history = max(self.env.observation.demand_windows)
        needed = max(self.env.episode_length, self.baselines.tuning.horizon_days) + history
        if self.training is not None:
            needed = max(
                needed,
                self.training.evaluation.validation_days + self.env.episode_length + history,
            )
        if days < needed:
            msg = (
                f"data.sample.min_on_sale_days ({days}) is shorter than one episode with its "
                f"history (and the training validation slice): need at least {needed}"
            )
            raise ValueError(msg)
        return self

    @model_validator(mode="after")
    def _check_stress_lead_times(self) -> Config:
        stress = self.evaluation.stress
        lead = self.env.lead_time
        delay = max(lead.late_delay_max_days, self.env.randomization.late_delay_max_days[1])
        longest = max((*stress.base_lead_days, lead.base_days)) + delay
        if self.env.transit_slots < longest:
            msg = (
                f"env.transit_slots ({self.env.transit_slots}) cannot hold the stress lead "
                f"time of {longest} days (evaluation.stress.base_lead_days + delay)"
            )
            raise ValueError(msg)
        return self

    def require_experiments(self) -> ExperimentsConfig:
        """The experiments section.

        Raises:
            ConfigError: If the config has none (configs/base.yaml defines it).
        """
        if self.experiments is None:
            msg = "no experiments settings: configs/base.yaml defines the experiments section"
            raise ConfigError(msg)
        return self.experiments

    def require_report(self) -> ReportConfig:
        """The report section.

        Raises:
            ConfigError: If no report config was given.
        """
        if self.report is None:
            msg = "no report settings: pass --config configs/report.yaml"
            raise ConfigError(msg)
        return self.report

    def require_training(self) -> TrainingConfig:
        """The training section.

        Raises:
            ConfigError: If no training config was given.
        """
        if self.training is None:
            msg = "no training settings: pass --config configs/ppo.yaml (or configs/smoke.yaml)"
            raise ConfigError(msg)
        return self.training

    def require_sagemaker(self) -> SageMakerConfig:
        """The SageMaker section.

        Raises:
            ConfigError: If it is missing.
        """
        if self.sagemaker is None:
            msg = "no sagemaker settings: add a sagemaker: section (see configs/base.yaml)"
            raise ConfigError(msg)
        return self.sagemaker

    @property
    def training_seed(self) -> int:
        """``training.seed``, or the top-level seed when unset."""
        t = self.require_training()
        return self.seed if t.seed is None else t.seed


def find_base_config(start: Path | None = None) -> Path:
    """Locate ``configs/base.yaml``.

    Uses ``$RL_INVENTORY_BASE_CONFIG`` if set, otherwise searches ``start`` (default:
    the working directory) and its parents.

    Raises:
        ConfigError: If no base config is found.
    """
    env_path = os.environ.get(BASE_CONFIG_ENV_VAR)
    if env_path:
        path = Path(env_path)
        if not path.is_file():
            msg = f"{BASE_CONFIG_ENV_VAR} points to a missing file: {path}"
            raise ConfigError(msg)
        return path
    here = (start or Path.cwd()).resolve()
    for directory in (here, *here.parents):
        candidate = directory / BASE_CONFIG_RELATIVE_PATH
        if candidate.is_file():
            return candidate
    msg = f"could not find {BASE_CONFIG_RELATIVE_PATH} in {here} or its parents"
    raise ConfigError(msg)


def read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file whose top level is a mapping (an empty file gives ``{}``)."""
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        msg = f"cannot read config file {path}: {exc}"
        raise ConfigError(msg) from exc
    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        msg = f"top level of {path} must be a mapping, got {type(data).__name__}"
        raise ConfigError(msg)
    return data


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``base`` updated by ``override``; nested mappings merge, other values replace."""
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(current, value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def parse_override(item: str) -> tuple[list[str], Any]:
    """Split ``"a.b.c=value"`` into a key path and a YAML-parsed value.

    Raises:
        ConfigError: If the item has no ``=`` or an empty key segment.
    """
    key, sep, raw = item.partition("=")
    keys = key.strip().split(".")
    if not sep or any(not k for k in keys):
        msg = f"override must look like 'section.key=value', got {item!r}"
        raise ConfigError(msg)
    return keys, yaml.safe_load(raw) if raw.strip() else None


def apply_overrides(data: Mapping[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """Apply dotted ``key.path=value`` overrides in order and return a new mapping."""
    result: dict[str, Any] = copy.deepcopy(dict(data))
    for item in overrides:
        keys, value = parse_override(item)
        node = result
        for k in keys[:-1]:
            child = node.setdefault(k, {})
            if not isinstance(child, dict):
                msg = f"cannot set {item!r}: {k!r} is not a section"
                raise ConfigError(msg)
            node = child
        node[keys[-1]] = value
    return result


def load_config(
    override_path: Path | None = None,
    overrides: Iterable[str] = (),
    base_path: Path | None = None,
) -> Config:
    """Build a validated :class:`Config`.

    Precedence, lowest to highest: ``base_path`` (default: :func:`find_base_config`),
    ``override_path``, then each dotted override in order.

    Raises:
        ConfigError: If a file cannot be read or an override is malformed.
        pydantic.ValidationError: If the merged values are invalid.
    """
    base_file = base_path or find_base_config()
    data = read_yaml(base_file)
    sources = [str(base_file)]
    if override_path is not None:
        data = deep_merge(data, read_yaml(override_path))
        sources.append(str(override_path))
    override_list = list(overrides)
    data = apply_overrides(data, override_list)
    config = Config.model_validate(data)
    logger.debug("loaded config from %s with %d override(s)", sources, len(override_list))
    return config
