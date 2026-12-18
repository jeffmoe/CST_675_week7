"""Daily cost and reward (plan Section 2.6).

For a store-item pair with unit price ``p``:

``c = (1 - gross_margin) * p``, ``h = holding_rate * c / days_per_year``,
``m = p - c`` and ``g = beta * m``.

The daily cost of a pair is ``h * I_{t+1} + (m + g) * U_t + K * 1{q_t > 0}``: holding
the stock left at the end of the day, the lost margin plus goodwill on unmet demand,
and a fixed cost per order placed. The reward is the negative of the cost summed over
pairs. Every function works elementwise on numpy arrays of pairs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


@dataclass(frozen=True)
class UnitCosts:
    """Per-unit cost rates of each pair (plan Section 2.6).

    Attributes:
        unit_cost: ``c``, what the retailer pays per unit.
        holding: ``h``, cost of holding one unit for one day.
        margin: ``m``, margin lost on one unit of unmet demand.
        goodwill: ``g``, goodwill penalty on one unit of unmet demand.
        fixed_order: ``K``, cost of placing one order (same for every pair).
    """

    unit_cost: FloatArray
    holding: FloatArray
    margin: FloatArray
    goodwill: FloatArray
    fixed_order: float

    @property
    def lost_sale(self) -> FloatArray:
        """``m + g``, the cost of one unit of lost demand."""
        total: FloatArray = self.margin + self.goodwill
        return total


def unit_costs(
    price: npt.ArrayLike,
    *,
    gross_margin: float,
    holding_rate: float,
    beta: float,
    fixed_order_cost: float,
    days_per_year: int,
) -> UnitCosts:
    """Cost rates from each pair's unit price and the cost assumptions (plan 2.6, 2.7).

    Raises:
        ValueError: If a price is negative or not finite, or a rate is out of range.
    """
    p = np.asarray(price, dtype=np.float64)
    if not np.all(np.isfinite(p)) or np.any(p < 0):
        msg = "unit prices must be finite and non-negative"
        raise ValueError(msg)
    if not 0 < gross_margin < 1 or holding_rate < 0 or beta < 0 or fixed_order_cost < 0:
        msg = "gross_margin must lie in (0, 1); holding_rate, beta and K must be non-negative"
        raise ValueError(msg)
    c = (1.0 - gross_margin) * p
    m = p - c
    return UnitCosts(
        unit_cost=c,
        holding=holding_rate * c / days_per_year,
        margin=m,
        goodwill=beta * m,
        fixed_order=float(fixed_order_cost),
    )


@dataclass(frozen=True)
class DailyCost:
    """One day's cost of each pair, by component.

    Attributes:
        holding: ``h * I_{t+1}``.
        lost_sales: ``(m + g) * U_t``.
        ordering: ``K * 1{q_t > 0}``.
    """

    holding: FloatArray
    lost_sales: FloatArray
    ordering: FloatArray

    @property
    def total(self) -> FloatArray:
        """Sum of the three components, per pair."""
        total: FloatArray = self.holding + self.lost_sales + self.ordering
        return total

    @property
    def reward(self) -> float:
        """Negative total cost summed over pairs, ``r_t`` of plan Section 2.6."""
        return -float(self.total.sum())


def daily_cost(
    on_hand_end: npt.ArrayLike,
    lost: npt.ArrayLike,
    ordered: npt.ArrayLike,
    rates: UnitCosts,
) -> DailyCost:
    """Cost components of one day for each pair.

    Args:
        on_hand_end: ``I_{t+1}``, stock left at the end of the day.
        lost: ``U_t``, unmet demand.
        ordered: ``q_t``, units ordered today (only ``q_t > 0`` matters).
        rates: Per-pair cost rates.
    """
    on_hand = np.asarray(on_hand_end, dtype=np.float64)
    unmet = np.asarray(lost, dtype=np.float64)
    placed = np.asarray(ordered) > 0
    return DailyCost(
        holding=rates.holding * on_hand,
        lost_sales=rates.lost_sale * unmet,
        ordering=np.where(placed, rates.fixed_order, 0.0),
    )
