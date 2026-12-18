"""Classical baseline policies the shared PPO policy must beat (plan Section 3.4).

Every policy orders in units and takes one parameter set per store-item slot:

* :class:`BaseStock`: ``q = max(0, round(S - IP))``.
* :class:`SsPolicy`: ``q = round(S - IP)`` if ``IP < s``, else 0.
* :class:`CappedBaseStock` (Xin, 2021): ``q = min(max(0, round(S - IP)), round(r))``.
* :class:`ForecastNewsvendor`: orders up to the quantile of forecast demand over the
  lead time plus one day at the critical ratio ``(m + g) / (m + g + h)``.

Parameters are in units here; :mod:`rl_inventory.policies.tuning` searches them in days
of cover (``S = z * mu``) so one grid fits every item.

:class:`FallbackPolicy` is the tuned base-stock policy that plan Section 4.5 falls back
to when data is missing or stale, a shock is detected, or the kill switch is pulled.
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats

from rl_inventory.policies.base import (
    FloatArray,
    IntArray,
    ObsArray,
    PolicyContext,
    PolicyError,
    order_up_to,
    round_half_up,
)

POISSON_DISPERSION = 1e-9
"""Below this matched ``alpha`` the lead-time demand is treated as Poisson."""


def _per_slot(name: str, values: npt.ArrayLike) -> FloatArray:
    out: FloatArray = np.atleast_1d(np.asarray(values, dtype=np.float64)).copy()
    if out.ndim != 1 or not np.all(np.isfinite(out)) or np.any(out < 0):
        msg = f"{name} must be a 1-d array of finite, non-negative values"
        raise PolicyError(msg)
    return out


def _check_slots(policy: str, size: int, context: PolicyContext) -> None:
    if size not in {1, context.n_slots}:
        msg = f"{policy} has {size} parameter sets for {context.n_slots} slots"
        raise PolicyError(msg)


class BaseStock:
    """Order up to ``S``: ``q = max(0, round(S - IP))``.

    Args:
        target: ``S`` per slot in units (a single value applies to every slot).
    """

    uses_observation: bool = False
    name: ClassVar[str] = "base_stock"

    def __init__(self, target: npt.ArrayLike) -> None:
        self.target = _per_slot("target", target)

    @classmethod
    def from_days(cls, target_days: npt.ArrayLike, mu: npt.ArrayLike) -> BaseStock:
        """``S = z * mu`` from a target ``z`` in days of cover."""
        return cls(np.asarray(target_days, dtype=np.float64) * np.asarray(mu, dtype=np.float64))

    def act(self, observation: ObsArray | None, context: PolicyContext) -> IntArray:
        """Requested units for today."""
        del observation
        _check_slots(self.name, len(self.target), context)
        return order_up_to(self.target, context.inventory_position)


class SsPolicy:
    """``(s, S)``: when ``IP < s`` order up to ``S``, else order nothing.

    Args:
        reorder_point: ``s`` per slot in units.
        target: ``S`` per slot in units, at least ``s``.
    """

    uses_observation: bool = False
    name: ClassVar[str] = "ss"

    def __init__(self, reorder_point: npt.ArrayLike, target: npt.ArrayLike) -> None:
        self.reorder_point = _per_slot("reorder_point", reorder_point)
        self.target = _per_slot("target", target)
        if self.reorder_point.shape != self.target.shape or np.any(
            self.reorder_point > self.target
        ):
            msg = "(s, S) needs one s per S and s <= S"
            raise PolicyError(msg)

    @classmethod
    def from_days(
        cls, reorder_days: npt.ArrayLike, target_days: npt.ArrayLike, mu: npt.ArrayLike
    ) -> SsPolicy:
        """``s = s_days * mu`` and ``S = S_days * mu``."""
        m = np.asarray(mu, dtype=np.float64)
        return cls(np.asarray(reorder_days, dtype=np.float64) * m, np.asarray(target_days) * m)

    def act(self, observation: ObsArray | None, context: PolicyContext) -> IntArray:
        """Requested units for today."""
        del observation
        _check_slots(self.name, len(self.target), context)
        ip = context.inventory_position
        q: IntArray = np.where(ip < self.reorder_point, order_up_to(self.target, ip), 0)
        return q.astype(np.int64)


class CappedBaseStock:
    """Base-stock with a largest order: ``q = min(max(0, round(S - IP)), round(r))``.

    Args:
        target: ``S`` per slot in units.
        cap: ``r`` per slot in units.
    """

    uses_observation: bool = False
    name: ClassVar[str] = "capped_base_stock"

    def __init__(self, target: npt.ArrayLike, cap: npt.ArrayLike) -> None:
        self.target = _per_slot("target", target)
        self.cap = _per_slot("cap", cap)
        if self.cap.shape != self.target.shape:
            msg = "capped base-stock needs one cap per target"
            raise PolicyError(msg)

    @classmethod
    def from_days(
        cls, target_days: npt.ArrayLike, cap_days: npt.ArrayLike, mu: npt.ArrayLike
    ) -> CappedBaseStock:
        """``S = z * mu`` and ``r = c * mu``."""
        m = np.asarray(mu, dtype=np.float64)
        return cls(np.asarray(target_days, dtype=np.float64) * m, np.asarray(cap_days) * m)

    def act(self, observation: ObsArray | None, context: PolicyContext) -> IntArray:
        """Requested units for today."""
        del observation
        _check_slots(self.name, len(self.target), context)
        q: IntArray = np.minimum(
            order_up_to(self.target, context.inventory_position), round_half_up(self.cap)
        )
        return q


def critical_ratio(lost_sale: npt.ArrayLike, holding: npt.ArrayLike) -> FloatArray:
    """``(m + g) / (m + g + h)``; 0 where both costs are 0."""
    u = np.asarray(lost_sale, dtype=np.float64)
    h = np.asarray(holding, dtype=np.float64)
    total = u + h
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio: FloatArray = np.where(total > 0, u / total, 0.0)
    return ratio


def lead_time_moments(
    means: npt.ArrayLike, dispersions: npt.ArrayLike
) -> tuple[FloatArray, FloatArray]:
    """Mean and variance of the sum of independent negative binomial days.

    Each day has ``E = m`` and ``Var = m + alpha * m^2`` (the demand model of
    :func:`rl_inventory.demand.forecast.sample_demand`). Inputs have shape (N, days).
    """
    m = np.asarray(means, dtype=np.float64)
    a = np.asarray(dispersions, dtype=np.float64)
    mean: FloatArray = m.sum(axis=1)
    var: FloatArray = (m + a * m**2).sum(axis=1)
    return mean, var


def nb_sum_quantile(means: npt.ArrayLike, dispersions: npt.ArrayLike, q: npt.ArrayLike) -> IntArray:
    """Quantile ``q`` of demand summed over days, by moment matching.

    The sum is approximated by one negative binomial with the same mean ``M`` and
    variance ``V``: ``alpha = (V - M) / M^2`` (Poisson when ``V <= M``). This is exact for
    a single day and needs no random draws (docs/design/decisions.md, ADR-025).

    Args:
        means: Daily forecast means, shape (N, days).
        dispersions: Daily ``alpha``, shape (N, days).
        q: Probability per slot, shape (N,) or scalar, in [0, 1).

    Returns:
        Integer quantiles, 0 where the mean is 0, shape (N,).
    """
    mean, var = lead_time_moments(means, dispersions)
    prob = np.broadcast_to(np.asarray(q, dtype=np.float64), mean.shape)
    out = np.zeros(mean.shape, dtype=np.float64)
    positive = mean > 0
    alpha = np.zeros_like(mean)
    alpha[positive] = np.maximum(var[positive] - mean[positive], 0.0) / mean[positive] ** 2
    nb = positive & (alpha > POISSON_DISPERSION)
    pois = positive & ~nb
    if nb.any():
        r = 1.0 / alpha[nb]
        out[nb] = stats.nbinom.ppf(prob[nb], r, r / (r + mean[nb]))
    if pois.any():
        out[pois] = stats.poisson.ppf(prob[pois], mean[pois])
    result: IntArray = np.nan_to_num(out, nan=0.0, posinf=0.0).astype(np.int64)
    return result


class ForecastNewsvendor:
    """Order up to the critical-ratio quantile of forecast demand over ``L + 1`` days.

    ``target = F^-1((m + g) / (m + g + h))`` with ``F`` the negative binomial lead-time
    demand of the forecast (:func:`nb_sum_quantile`); ``q = max(0, target - IP)``. The
    costs and forecasts come from the :class:`~rl_inventory.policies.base.PolicyContext`,
    so the policy has no tuned parameters.

    Args:
        max_ratio: Upper clip on the critical ratio, so the quantile stays finite.
    """

    uses_observation: bool = False
    name: ClassVar[str] = "newsvendor"

    def __init__(self, max_ratio: float = 0.9999) -> None:
        if not 0 < max_ratio < 1:
            msg = "max_ratio must lie in (0, 1)"
            raise PolicyError(msg)
        self.max_ratio = max_ratio

    def targets(self, context: PolicyContext) -> IntArray:
        """Order-up-to level per slot in units."""
        ratio = np.minimum(critical_ratio(context.lost_sale, context.holding), self.max_ratio)
        return nb_sum_quantile(context.forecast_window, context.dispersion_window, ratio)

    def act(self, observation: ObsArray | None, context: PolicyContext) -> IntArray:
        """Requested units for today."""
        del observation
        return order_up_to(self.targets(context), context.inventory_position)


class FallbackPolicy(BaseStock):
    """The tuned base-stock policy used as the fallback of plan Section 4.5."""

    name: ClassVar[str] = "fallback"

    @classmethod
    def from_table(
        cls, table: pd.DataFrame, store_id: npt.ArrayLike, item_id: npt.ArrayLike
    ) -> FallbackPolicy:
        """Targets from a tuning table (see :func:`rl_inventory.policies.tuning.tune`).

        Raises:
            PolicyError: If a pair has no tuned base-stock row.
        """
        rows = table[table["policy"] == BaseStock.name].set_index(["store_id", "item_id"])
        keys = pd.MultiIndex.from_arrays(
            [np.asarray(store_id).astype(str), np.asarray(item_id).astype(str)]
        )
        missing = keys.difference(rows.index)
        if len(missing):
            msg = f"no tuned base-stock target for {len(missing)} pair(s), e.g. {missing[0]}"
            raise PolicyError(msg)
        return cls(rows.loc[keys, "target"].to_numpy(dtype=np.float64))
