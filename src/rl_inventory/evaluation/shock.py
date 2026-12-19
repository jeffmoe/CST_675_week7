"""Shock detection and the fallback switch (plan Sections 4.4 and 4.5).

:class:`ShockDetector` watches each store-item pair:

* demand outside the forecast's central ``interval`` (80% by default) on
  ``trigger_days`` consecutive days switches the pair to the fallback policy and lifts
  the smoothing cap of its supplier (``cap_lifted``, plan 2.4);
* missing or stale inputs (no forecast, a non-finite observation, data older than
  ``stale_after_days``) switch it at once, before that day's order;
* ``recovery_days`` consecutive normal days (inputs fine, demand inside the interval)
  switch it back. A supplier's cap is restored when none of its pairs is still in a
  shock fallback.

Every switch is logged and kept as a :class:`SwitchEvent`. :class:`GuardedPolicy` wraps
a primary policy (PPO) and the tuned base-stock fallback around a detector.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import numpy.typing as npt

from rl_inventory.config import ShockDetectionConfig
from rl_inventory.policies.base import IntArray, ObsArray, Policy, PolicyContext
from rl_inventory.policies.baselines import nb_sum_quantile

logger = logging.getLogger(__name__)

BoolArray = npt.NDArray[np.bool_]
Reason = Literal["shock", "inputs"]


@dataclass(frozen=True)
class SwitchEvent:
    """One pair moving to or from its fallback.

    Attributes:
        day: Day of the episode.
        pair: Pair index.
        store_id, item_id, supplier_id: Ids of the pair.
        to_fallback: True when switching to the fallback, False when switching back.
        reason: ``shock`` (demand outside the interval) or ``inputs`` (missing/stale).
    """

    day: int
    pair: int
    store_id: str
    item_id: str
    supplier_id: str
    to_fallback: bool
    reason: Reason


def forecast_interval(
    mean: npt.ArrayLike, dispersion: npt.ArrayLike, interval: float
) -> tuple[IntArray, IntArray]:
    """Lower and upper bounds of the central ``interval`` of one day's demand."""
    m = np.nan_to_num(np.asarray(mean, dtype=np.float64))[:, None]
    a = np.nan_to_num(np.asarray(dispersion, dtype=np.float64))[:, None]
    tail = (1.0 - interval) / 2.0
    return nb_sum_quantile(m, a, tail), nb_sum_quantile(m, a, 1.0 - tail)


@dataclass
class ShockDetector:
    """Per-pair switch between a policy and its fallback.

    Args:
        settings: Interval, ``N`` (trigger), ``M`` (recovery) and staleness limit.
        store_id, item_id, supplier_id: Ids of the pairs, shape (N,).
        on_lift: Called with the suppliers whose cap must be lifted.
        on_restore: Called with the suppliers whose cap may be restored.
    """

    settings: ShockDetectionConfig
    store_id: npt.NDArray[np.str_]
    item_id: npt.NDArray[np.str_]
    supplier_id: npt.NDArray[np.str_]
    on_lift: Callable[[set[str]], None] = lambda _s: None
    on_restore: Callable[[set[str]], None] = lambda _s: None
    events: list[SwitchEvent] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = len(self.store_id)
        self.active: BoolArray = np.zeros(n, dtype=bool)
        self.reason: npt.NDArray[np.str_] = np.full(n, "", dtype="<U6")
        self._outside_run = np.zeros(n, dtype=np.int64)
        self._normal_run = np.zeros(n, dtype=np.int64)
        self._bad_inputs: BoolArray = np.zeros(n, dtype=bool)

    def _switch(self, pairs: npt.NDArray[np.int64], day: int, *, on: bool, why: Reason) -> None:
        for p in pairs.tolist():
            event = SwitchEvent(
                day,
                p,
                str(self.store_id[p]),
                str(self.item_id[p]),
                str(self.supplier_id[p]),
                on,
                why,
            )
            self.events.append(event)
            logger.info(
                "day %d: %s %s/%s (%s)",
                day,
                "fallback for" if on else "policy back for",
                event.store_id,
                event.item_id,
                why,
            )

    def check_inputs(self, bad: npt.ArrayLike, day: int) -> None:
        """Switch pairs with missing or stale inputs to the fallback before ordering."""
        mask = np.asarray(bad, dtype=bool)
        self._bad_inputs = mask
        new = np.flatnonzero(mask & ~self.active)
        if new.size:
            self.active[new] = True
            self.reason[new] = "inputs"
            self._normal_run[new] = 0
            self._switch(new, day, on=True, why="inputs")
        self._normal_run[mask] = 0

    def observe(self, outside: npt.ArrayLike, day: int) -> None:
        """Count today's demand against the interval; switch pairs on or back."""
        out = np.asarray(outside, dtype=bool) & ~self._bad_inputs
        self._outside_run = np.where(out, self._outside_run + 1, 0)
        trigger = np.flatnonzero(
            (self._outside_run >= self.settings.trigger_days) & (self.reason != "shock")
        )
        if trigger.size:
            was_inputs = self.active[trigger]
            self.active[trigger] = True
            self.reason[trigger] = "shock"
            self._normal_run[trigger] = 0
            self._switch(trigger[~was_inputs], day, on=True, why="shock")
            self.on_lift({str(s) for s in self.supplier_id[trigger]})
        normal = ~out & ~self._bad_inputs
        self._normal_run = np.where(normal & self.active, self._normal_run + 1, 0)
        back = np.flatnonzero(self.active & (self._normal_run >= self.settings.recovery_days))
        if back.size:
            reasons = self.reason[back].copy()
            self.active[back] = False
            self.reason[back] = ""
            self._normal_run[back] = 0
            why: Reason
            for why in ("shock", "inputs"):
                picked = back[reasons == why]
                if picked.size:
                    self._switch(picked, day, on=False, why=why)
            released = {str(s) for s in self.supplier_id[back[reasons == "shock"]]}
            still = {str(s) for s in self.supplier_id[self.reason == "shock"]}
            if released - still:
                self.on_restore(released - still)


class GuardedPolicy:
    """A primary policy behind a shock detector, falling back to a tuned base-stock.

    Each day :meth:`act` checks the inputs, orders with the primary policy except where
    the detector is active, and remembers today's forecast interval;
    :meth:`observe_demand`, called by the runner after the day, feeds the realized
    demand to the detector.

    Args:
        primary: Policy used while a pair is normal (PPO).
        fallback: Policy used while it is not (the tuned base-stock, plan 4.5).
        detector: The pairs' detector.
        input_age_days: Age of each pair's inputs in days (0 in simulation), checked
            against ``stale_after_days``.
    """

    def __init__(
        self,
        primary: Policy,
        fallback: Policy,
        detector: ShockDetector,
        input_age_days: npt.ArrayLike | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.detector = detector
        self.uses_observation = primary.uses_observation or fallback.uses_observation
        n = len(detector.store_id)
        self.input_age_days = np.zeros(n) if input_age_days is None else np.asarray(input_age_days)
        self._bounds: tuple[IntArray, IntArray] | None = None
        self._day = 0
        self.last_actions: IntArray | None = None
        self.last_fallback: BoolArray = np.zeros(n, dtype=bool)

    def act(self, observation: ObsArray | None, context: PolicyContext) -> IntArray:
        """Today's requested units, per pair from the primary or the fallback."""
        self._day = context.day
        bad = ~np.isfinite(context.forecast_mean) | (
            self.input_age_days > self.detector.settings.stale_after_days
        )
        if observation is not None:
            bad |= ~np.isfinite(observation).all(axis=1)
        self.detector.check_inputs(bad, context.day)
        self._bounds = forecast_interval(
            context.forecast_window[:, 0],
            context.dispersion_window[:, 0],
            self.detector.settings.interval,
        )
        safe_obs = None if observation is None else np.nan_to_num(observation)
        primary = self.primary.act(safe_obs, context)
        self.last_actions = getattr(self.primary, "last_actions", None)
        backup = self.fallback.act(safe_obs, context)
        self.last_fallback = self.detector.active.copy()
        out: IntArray = np.where(self.last_fallback, backup, primary).astype(np.int64)
        return out

    def observe_demand(self, demand: npt.ArrayLike) -> None:
        """Feed the day's realized demand to the detector."""
        if self._bounds is None:
            return
        low, high = self._bounds
        d = np.asarray(demand)
        self.detector.observe((d < low) | (d > high), self._day)
