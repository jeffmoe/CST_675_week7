"""Episodes: start date, domain randomization and demand shocks (plan Section 4.2).

An episode runs ``env.episode_length`` days (365) from a random start date inside the
training window. The start leaves enough earlier days for the trailing demand features,
and every pair in the episode must have a forecast on every day it touches.

Each episode redraws the lead-time spread, late rate, warehouse fill rate, demand noise
and cost parameters within the ranges of ``env.randomization`` (plan Section 2.7).
With probability ``env.shocks.probability`` it also gets one demand jump or drop on a
random window. Every draw comes from the ``numpy.random.Generator`` passed in.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from rl_inventory.config import Config, ShockConfig
from rl_inventory.env.panel import PairPanel

FloatArray = npt.NDArray[np.float64]


class ScenarioError(ValueError):
    """Raised when no valid episode can be drawn from the panel."""


@dataclass(frozen=True)
class EpisodeParams:
    """Simulator settings of one episode (fixed in evaluation, drawn in training).

    Attributes:
        base_lead_days: Store lead time when an order is on time.
        late_rate: Probability that an order is late.
        late_delay_min_days: Shortest extra delay of a late order.
        late_delay_max_days: Longest extra delay of a late order.
        warehouse_fill_rate: Share of requests the warehouse can fill.
        demand_noise: Multiplier on the negative binomial dispersion.
        holding_rate: Yearly holding cost as a share of unit cost.
        gross_margin: Margin as a share of price.
        beta: Goodwill penalty as a multiple of unit margin.
    """

    base_lead_days: int
    late_rate: float
    late_delay_min_days: int
    late_delay_max_days: int
    warehouse_fill_rate: float
    demand_noise: float
    holding_rate: float
    gross_margin: float
    beta: float

    def _delays(self) -> FloatArray:
        return np.arange(self.late_delay_min_days, self.late_delay_max_days + 1, dtype=float)

    @property
    def lead_time_mean(self) -> float:
        """Expected lead time in days."""
        return self.base_lead_days + self.late_rate * float(self._delays().mean())

    @property
    def lead_time_std(self) -> float:
        """Standard deviation of the lead time in days."""
        delays = self._delays()
        mean = self.late_rate * float(delays.mean())
        second = self.late_rate * float((delays**2).mean())
        return float(np.sqrt(max(second - mean**2, 0.0)))


def base_params(config: Config) -> EpisodeParams:
    """Episode settings straight from the config, without randomization."""
    lead = config.env.lead_time
    return EpisodeParams(
        base_lead_days=lead.base_days,
        late_rate=lead.late_rate,
        late_delay_min_days=lead.late_delay_min_days,
        late_delay_max_days=lead.late_delay_max_days,
        warehouse_fill_rate=config.env.warehouse.fill_rate,
        demand_noise=1.0,
        holding_rate=config.costs.holding_rate,
        gross_margin=config.costs.gross_margin,
        beta=config.costs.goodwill_beta,
    )


def draw_params(config: Config, rng: np.random.Generator) -> EpisodeParams:
    """Draw episode settings within ``env.randomization`` (uniform; beta from the grid)."""
    r = config.env.randomization
    min_delay = config.env.lead_time.late_delay_min_days
    lo, hi = r.late_delay_max_days
    return EpisodeParams(
        base_lead_days=config.env.lead_time.base_days,
        late_rate=float(rng.uniform(*r.late_rate)),
        late_delay_min_days=min_delay,
        late_delay_max_days=int(rng.integers(max(lo, min_delay), hi + 1)),
        warehouse_fill_rate=float(rng.uniform(*r.warehouse_fill_rate)),
        demand_noise=float(rng.uniform(*r.demand_noise)),
        holding_rate=float(rng.uniform(*r.holding_rate)),
        gross_margin=float(rng.uniform(*r.gross_margin)),
        beta=float(rng.choice(np.asarray(config.costs.goodwill_beta_grid))),
    )


@dataclass(frozen=True)
class Shock:
    """A demand jump (multiplier > 1) or drop (< 1) on days ``start .. start + length - 1``."""

    kind: Literal["jump", "drop"]
    start: int
    length: int
    multiplier: float

    def multipliers(self, n_days: int) -> FloatArray:
        """Per-day demand multiplier over the episode (1 outside the shock)."""
        out = np.ones(n_days)
        out[self.start : self.start + self.length] = self.multiplier
        return out


def draw_shock(shocks: ShockConfig, n_days: int, rng: np.random.Generator) -> Shock | None:
    """With probability ``shocks.probability``, a jump or drop (equally likely) on a window."""
    if rng.random() >= shocks.probability:
        return None
    kind: Literal["jump", "drop"] = "jump" if rng.random() < 0.5 else "drop"  # noqa: PLR2004
    bounds = shocks.jump_multiplier if kind == "jump" else shocks.drop_multiplier
    length = int(rng.integers(shocks.duration_days[0], shocks.duration_days[1] + 1))
    length = min(length, n_days)
    start = int(rng.integers(0, n_days - length + 1))
    return Shock(kind=kind, start=start, length=length, multiplier=float(rng.uniform(*bounds)))


def valid_starts(
    panel: PairPanel,
    window: tuple[dt.date, dt.date],
    episode_length: int,
    history_days: int,
) -> npt.NDArray[np.int64]:
    """Panel columns where an episode may start.

    An episode starting at column ``s`` uses columns ``s - history_days`` to
    ``s + episode_length - 1``; all of them must lie inside ``window`` and every pair
    must have a forecast on each of them.
    """
    lo = max(panel.offset(window[0]), 0) + history_days
    hi = min(panel.offset(window[1]), panel.n_days - 1) - episode_length + 1
    if hi < lo:
        return np.empty(0, dtype=np.int64)
    gaps = np.isnan(panel.forecast_mean).any(axis=0)
    gap_count = np.concatenate([[0], np.cumsum(gaps)])
    starts = np.arange(lo, hi + 1, dtype=np.int64)
    clean = gap_count[starts + episode_length] == gap_count[starts - history_days]
    result: npt.NDArray[np.int64] = starts[clean]
    return result


@dataclass(frozen=True)
class Scenario:
    """Everything random about one episode.

    Attributes:
        start: Panel column of the first simulated day.
        length: Number of simulated days.
        params: Simulator settings.
        shock: Injected shock, or None.
    """

    start: int
    length: int
    params: EpisodeParams
    shock: Shock | None

    def demand_multipliers(self) -> FloatArray:
        """Per-day multiplier on mean demand (all ones without a shock)."""
        if self.shock is None:
            return np.ones(self.length)
        return self.shock.multipliers(self.length)


def history_days(config: Config) -> int:
    """Days before the start needed by the trailing demand features."""
    return max(config.env.observation.demand_windows)


def draw_scenario(
    panel: PairPanel,
    config: Config,
    rng: np.random.Generator,
    *,
    randomize: bool | None = None,
    shocks: bool = True,
    start: int | None = None,
    length: int | None = None,
) -> Scenario:
    """Draw one episode inside the training window.

    Args:
        panel: Demand inputs of the episode's pairs.
        config: Episode length, ranges and the training window.
        rng: Source of every random draw.
        randomize: Draw settings (default: ``env.randomization.enabled``); else use the
            config's base values.
        shocks: Whether a shock may be injected.
        start: Fixed start column (for evaluation); drawn when None.
        length: Episode length (default ``env.episode_length``).

    Raises:
        ScenarioError: If no start leaves enough history and room in the window.
    """
    days = config.env.episode_length if length is None else length
    if start is None:
        split = config.data.split
        starts = valid_starts(
            panel, (split.train_start, split.train_end), days, history_days(config)
        )
        if len(starts) == 0:
            msg = (
                f"no {days}-day episode with {history_days(config)} days of history fits "
                "the training window with a forecast for every pair"
            )
            raise ScenarioError(msg)
        start = int(rng.choice(starts))
    use_random = config.env.randomization.enabled if randomize is None else randomize
    params = draw_params(config, rng) if use_random else base_params(config)
    shock = draw_shock(config.env.shocks, days, rng) if shocks else None
    return Scenario(start=start, length=days, params=params, shock=shock)
