"""Run any :class:`~rl_inventory.policies.base.Policy` through the simulator with the fixed rules.

Orders go through :meth:`~rl_inventory.env.engine.InventoryEngine.step_quantities`, so a
baseline faces the same warehouse allocation and supplier smoothing (plan 2.4) as PPO.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import logging
from typing import Any, Literal

import numpy as np

from rl_inventory.config import Config
from rl_inventory.env.allocation import WarehouseAllocator
from rl_inventory.env.engine import DemandSource, EngineInputs, EngineSettings, InventoryEngine
from rl_inventory.env.metrics import world_metrics
from rl_inventory.env.observation import build_feature_spec
from rl_inventory.env.panel import PairPanel
from rl_inventory.env.scenario import EpisodeParams, Scenario, draw_scenario, history_days
from rl_inventory.env.smoothing import SupplierSmoother
from rl_inventory.policies.base import Policy

logger = logging.getLogger(__name__)

Period = Literal["train", "holdout"]


class SimulationError(ValueError):
    """Raised when a period does not fit the panel or has no forecast."""


@dataclasses.dataclass
class Run:
    """An engine with its fixed rules."""

    engine: InventoryEngine
    allocator: WarehouseAllocator
    smoother: SupplierSmoother | None

    def metrics(self) -> dict[str, Any]:
        """:func:`~rl_inventory.env.metrics.world_metrics` of the run so far."""
        return world_metrics(self.engine, self.allocator, self.smoother)


def build_run(
    inputs: EngineInputs,
    params: EpisodeParams,
    config: Config,
    rng: np.random.Generator,
    *,
    settings: EngineSettings | None = None,
) -> Run:
    """Engine over ``inputs`` with the allocation and smoothing rules of ``config``."""
    allocator = WarehouseAllocator(config.env.floor)
    smoother = SupplierSmoother.from_config(config)
    engine = InventoryEngine(
        inputs,
        params,
        settings or EngineSettings.from_config(config),
        build_feature_spec(config),
        rng,
        allocate=allocator,
        smooth=smoother,
    )
    return Run(engine=engine, allocator=allocator, smoother=smoother)


def run_policy(policy: Policy, engine: InventoryEngine) -> None:
    """Step ``engine`` to the end of its episode with ``policy``'s orders."""
    while not engine.done:
        observation = engine.observe() if policy.uses_observation else None
        engine.step_quantities(policy.act(observation, engine.policy_context()))


def period_scenario(
    panel: PairPanel, config: Config, period: Period, rng: np.random.Generator
) -> Scenario:
    """Base-case episode (no randomization or shocks) of ``period``.

    ``train`` draws an ``env.episode_length`` start in the training window; ``holdout``
    starts on ``holdout_start`` and runs to the end of the holdout or of the episode
    length, whichever comes first.

    Raises:
        SimulationError: If the period does not fit the panel.
    """
    if period == "train":
        return draw_scenario(panel, config, rng, randomize=False, shocks=False)
    split = config.data.split
    start = panel.offset(split.holdout_start)
    end = min(panel.offset(split.holdout_end), panel.n_days - 1)
    length = min(config.env.episode_length, end - start + 1)
    if start - history_days(config) < 0 or length < 1:
        msg = f"the holdout from {split.holdout_start} does not fit the panel"
        raise SimulationError(msg)
    return draw_scenario(
        panel, config, rng, randomize=False, shocks=False, start=start, length=length
    )


def simulate_period(
    policy: Policy,
    panel: PairPanel,
    config: Config,
    period: Period,
    *,
    seed: int | None = None,
    demand_source: DemandSource = "model",
) -> dict[str, Any]:
    """Simulate ``policy`` over one base-case episode of ``period``; returns the metrics.

    Raises:
        SimulationError: If the period does not fit or a pair has no forecast in it.
    """
    rng = np.random.default_rng(config.seed if seed is None else seed)
    scenario = period_scenario(panel, config, period, rng)
    inputs = EngineInputs.from_panel(panel, scenario, history_days(config), demand_source)
    if np.isnan(inputs.forecast_mean).any():
        msg = f"some pairs have no forecast in the {period} period"
        raise SimulationError(msg)
    run = build_run(inputs, scenario.params, config, rng)
    run_policy(policy, run.engine)
    metrics = run.metrics()
    first = dt.date.fromisoformat(str(inputs.dates[0]))
    metrics.update(period=period, start_date=first.isoformat(), demand_source=demand_source)
    logger.info(
        "%s period from %s: cost %.1f, fill rate %.4f, worst store %s at %.4f",
        period,
        first,
        metrics["total_cost"],
        metrics["fill_rate"],
        metrics["worst_store"],
        metrics["worst_store_fill_rate"],
    )
    return metrics
