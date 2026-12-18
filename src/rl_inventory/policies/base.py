"""The ordering-policy interface shared by PPO and the baselines (plan Sections 2.3, 3.4).

A :class:`Policy` maps a day's observations and a :class:`PolicyContext` to requested
order quantities in units, one per slot (store-item pair). The engine sends those
requests through the same fixed allocation and smoothing rules whatever policy made
them (:meth:`rl_inventory.env.engine.InventoryEngine.step_quantities`).

PPO acts in days of cover ``k``; :class:`DaysOfCoverPolicy` turns ``k`` into units with
the order rule of plan 2.3, ``q = max(0, round(k * mu_hat - IP))``.

This module does not import the engine, so the engine can import it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
ObsArray = npt.NDArray[np.float32]


class PolicyError(ValueError):
    """Raised on invalid policy parameters or actions."""


def round_half_up(values: npt.ArrayLike) -> IntArray:
    """Round to the nearest integer, halves up (docs/design/decisions.md, ADR-001)."""
    rounded: IntArray = np.floor(np.asarray(values, dtype=np.float64) + 0.5).astype(np.int64)
    return rounded


def order_up_to(target: npt.ArrayLike, position: npt.ArrayLike) -> IntArray:
    """``max(0, round(target - IP))``: the units that lift ``IP`` to ``target``."""
    gap = np.asarray(target, dtype=np.float64) - np.asarray(position, dtype=np.float64)
    q: IntArray = np.maximum(round_half_up(gap), 0)
    return q


@dataclass(frozen=True)
class PolicyContext:
    """What a policy may know about each slot on the day it orders.

    Attributes:
        day: Day of the episode, from 0.
        inventory_position: ``IP``, recorded on-hand plus in transit, shape (N,).
        forecast_mean: ``mu_hat`` for today, shape (N,).
        forecast_window: ``mu_hat`` for today and the next ``L`` days, shape (N, L + 1).
        dispersion_window: Negative binomial ``alpha`` for the same days, shape (N, L + 1).
        mu: Long-run mean daily demand of each pair, shape (N,).
        holding: ``h``, holding cost per unit-day, shape (N,).
        lost_sale: ``m + g``, cost per unit of lost demand, shape (N,).
        fixed_order: ``K``, cost per order placed.
        lead_time_days: ``L``, the base lead time.
        max_days_of_cover: Largest days-of-cover action.
    """

    day: int
    inventory_position: IntArray
    forecast_mean: FloatArray
    forecast_window: FloatArray
    dispersion_window: FloatArray
    mu: FloatArray
    holding: FloatArray
    lost_sale: FloatArray
    fixed_order: float
    lead_time_days: int
    max_days_of_cover: int

    @property
    def n_slots(self) -> int:
        """N."""
        return len(self.inventory_position)

    @property
    def lead_time_forecast(self) -> FloatArray:
        """``D_hat^(L+1)``, forecast demand over today and the next ``L`` days, shape (N,)."""
        total: FloatArray = self.forecast_window.sum(axis=1)
        return total


@runtime_checkable
class Policy(Protocol):
    """Anything that orders: requested units per slot from observations and context."""

    uses_observation: bool
    """Whether :meth:`act` reads ``observation``; if not, the runner may pass None."""

    def act(self, observation: ObsArray | None, context: PolicyContext) -> IntArray:
        """Requested order quantities in units, non-negative integers, shape (N,)."""
        ...


def days_of_cover_quantities(
    k: npt.ArrayLike, forecast_mean: npt.ArrayLike, position: npt.ArrayLike, max_k: int
) -> IntArray:
    """``q = max(0, round(k * mu_hat - IP))`` for integer ``k`` in ``0..max_k``.

    Raises:
        PolicyError: If ``k`` is not integer, has the wrong shape or is out of range.
    """
    actions = np.asarray(k)
    mu_hat = np.asarray(forecast_mean, dtype=np.float64)
    if actions.shape != mu_hat.shape or not np.issubdtype(actions.dtype, np.integer):
        msg = (
            f"actions must be {mu_hat.shape[0]} integers, got shape {actions.shape} "
            f"and dtype {actions.dtype}"
        )
        raise PolicyError(msg)
    if np.any(actions < 0) or np.any(actions > max_k):
        msg = f"actions must lie in 0..{max_k}"
        raise PolicyError(msg)
    return order_up_to(actions * mu_hat, position)


ActionSource = Callable[[ObsArray | None, PolicyContext], npt.ArrayLike]


class DaysOfCoverPolicy:
    """Adapter from days-of-cover actions ``k`` to units.

    Args:
        actions: Fixed ``k`` per slot (a scalar is broadcast), or a function of the
            observation and context returning ``k`` (for example a PPO policy's
            ``predict``).
        uses_observation: Whether ``actions`` reads the observation (True for PPO).
    """

    def __init__(self, actions: npt.ArrayLike | ActionSource, *, uses_observation: bool = False):
        self._actions = actions
        self.uses_observation = uses_observation

    def actions(self, observation: ObsArray | None, context: PolicyContext) -> IntArray:
        """``k`` per slot for today."""
        source = self._actions
        raw = source(observation, context) if callable(source) else source
        k = np.broadcast_to(np.asarray(raw), (context.n_slots,))
        if not np.issubdtype(k.dtype, np.integer):
            msg = f"days-of-cover actions must be integers, got dtype {k.dtype}"
            raise PolicyError(msg)
        out: IntArray = k.astype(np.int64)
        return out

    def act(self, observation: ObsArray | None, context: PolicyContext) -> IntArray:
        """Units for today: ``max(0, round(k * mu_hat - IP))``."""
        return days_of_cover_quantities(
            self.actions(observation, context),
            context.forecast_mean,
            context.inventory_position,
            context.max_days_of_cover,
        )
