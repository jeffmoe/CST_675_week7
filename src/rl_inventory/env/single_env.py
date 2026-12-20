"""Gymnasium environment for one store-item pair (plan Sections 2.1 to 2.6, 4.2).

Each episode picks a pair (or uses a fixed one), draws a scenario from the training
window and simulates it with :class:`~rl_inventory.env.engine.InventoryEngine`.

The learning reward is ``-daily_cost / (mu * price)``: dividing by the pair's typical
daily sales value puts slow and fast sellers on one scale (docs/design/decisions.md,
ADR-008). The optional ``reward`` shaping terms (ADR-044) are added to the learner's
cost only. The raw cost components stay in ``info`` for evaluation.
"""

from __future__ import annotations

from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
import numpy.typing as npt
from gymnasium import spaces

from rl_inventory.config import Config
from rl_inventory.env.engine import (
    DemandSource,
    EngineInputs,
    EngineSettings,
    InventoryEngine,
)
from rl_inventory.env.observation import FeatureSpec, build_feature_spec
from rl_inventory.env.panel import PairPanel
from rl_inventory.env.scenario import Scenario, draw_scenario, history_days
from rl_inventory.env.shaping import shaping_cost

ObsType = npt.NDArray[np.float32]


class SingleStoreItemEnv(gym.Env[ObsType, np.int64]):
    """One store-item pair, one day per step, action = days of cover ``k`` in 0..21.

    Args:
        panel: Demand inputs; one pair is simulated per episode.
        config: Simulator, cost and scenario settings.
        pair: Fixed pair index; drawn uniformly each episode when None.
        randomize: Domain randomization (default: ``env.randomization.enabled``).
        shocks: Whether shocks may be injected.
        demand_source: ``model`` samples demand; ``replay`` replays history.
        start: Fixed start column (evaluation); drawn from the training window when None.
        episode_length: Days per episode (default ``env.episode_length``).
    """

    metadata: dict[str, Any] = {"render_modes": []}  # noqa: RUF012 - gymnasium API

    def __init__(
        self,
        panel: PairPanel,
        config: Config,
        *,
        pair: int | None = None,
        randomize: bool | None = None,
        shocks: bool = True,
        demand_source: DemandSource = "model",
        start: int | None = None,
        episode_length: int | None = None,
    ) -> None:
        super().__init__()
        if panel.n_pairs == 0:
            msg = "the panel has no pairs"
            raise ValueError(msg)
        if pair is not None and not 0 <= pair < panel.n_pairs:
            msg = f"pair must be in 0..{panel.n_pairs - 1}"
            raise ValueError(msg)
        self.panel = panel
        self.config = config
        self.pair = pair
        self.randomize = randomize
        self.shocks = shocks
        self.demand_source: DemandSource = demand_source
        self.start = start
        self.episode_length = episode_length
        self.feature_spec: FeatureSpec = build_feature_spec(config)
        self.settings = EngineSettings.from_config(config)
        self.action_space = spaces.Discrete(config.env.n_actions)
        self.observation_space = spaces.Box(
            low=self.feature_spec.low, high=self.feature_spec.high, dtype=np.float32
        )
        self.engine: InventoryEngine | None = None
        self.scenario: Scenario | None = None
        self._scale = 1.0
        self._last_obs: ObsType = np.zeros(self.feature_spec.size, dtype=np.float32)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[ObsType, dict[str, Any]]:
        """Start an episode: pick the pair, draw the scenario and build the engine."""
        super().reset(seed=seed, options=options)
        rng = self.np_random
        index = self.pair if self.pair is not None else int(rng.integers(self.panel.n_pairs))
        one = self.panel.select([index])
        self.scenario = draw_scenario(
            one,
            self.config,
            rng,
            randomize=self.randomize,
            shocks=self.shocks,
            start=self.start,
            length=self.episode_length,
        )
        inputs = EngineInputs.from_panel(
            one, self.scenario, history_days(self.config), self.demand_source
        )
        self.engine = InventoryEngine(
            inputs, self.scenario.params, self.settings, self.feature_spec, rng
        )
        self._scale = float(inputs.mu[0] * inputs.unit_price[0])
        self._last_obs = self.engine.observe()[0]
        info = {
            "pair": index,
            "store_id": str(one.store_id[0]),
            "item_id": str(one.item_id[0]),
            "start_date": str(inputs.dates[0]),
            "shock": None if self.scenario.shock is None else self.scenario.shock.kind,
        }
        return self._last_obs, info

    def step(
        self, action: np.int64 | int
    ) -> tuple[ObsType, SupportsFloat, bool, bool, dict[str, Any]]:
        """Simulate one day with days-of-cover target ``action``."""
        if self.engine is None:
            msg = "call reset() before step()"
            raise RuntimeError(msg)
        engine = self.engine
        result = engine.step(np.asarray([int(action)], dtype=np.int64))
        cost = result.cost
        total = float(cost.total[0])
        extra = shaping_cost(
            self.config.reward,
            floor=self.config.env.floor,
            demand=result.demand,
            sales=result.sales,
            on_hand=engine.trace.on_hand[engine.day - 1],
            mu=engine.inputs.mu,
            unit_price=engine.inputs.unit_price,
        )
        reward = -(total + float(extra[0])) / self._scale
        if not result.done:
            self._last_obs = engine.observe()[0]
        days = slice(0, engine.day)
        info = {
            "holding_cost": float(cost.holding[0]),
            "lost_sales_cost": float(cost.lost_sales[0]),
            "ordering_cost": float(cost.ordering[0]),
            "total_cost": total,
            "demand": int(result.demand[0]),
            "sales": int(result.sales[0]),
            "lost": int(result.lost[0]),
            "order": int(result.orders[0]),
            "shipped": int(result.shipped[0]),
            "cum_demand": int(engine.trace.demand[days].sum()),
            "cum_sales": int(engine.trace.sales[days].sum()),
            "fill_rate": engine.fill_rate(),
        }
        # The episode ends on a time limit, not a terminal state.
        return self._last_obs, reward, False, result.done, info
