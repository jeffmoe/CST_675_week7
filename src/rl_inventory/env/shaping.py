"""Optional reward-shaping terms for training (ADR-044).

The learning reward is ``-daily_cost / (mu * price)`` (ADR-008). The ``reward`` section of
the config can add two penalties to the daily cost *seen by the learner*:

- ``floor_breach_penalty``: per unit of a pair's demand served below the store's
  fill-rate floor on that day, ``max(0, floor * demand - sales)``, priced at
  ``floor_breach_penalty * price``. It pushes against the too-conservative case
  (stockouts, low fill), in the role of the brief's larger penalty for losses.
- ``excess_cover_penalty``: per unit of end-of-day stock above
  ``excess_cover_days * mu``, priced at ``excess_cover_penalty * price`` per day. It
  pushes against the too-risky case (hoarding, holding cost dominant).

Both default to 0, which leaves the reward unchanged. They never enter the raw cost:
the engine's trace, the episode metrics, validation and ``rl-inventory evaluate`` all
keep the plan 2.6 cost, so shaped and unshaped runs are compared on the same measure.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from rl_inventory.config import RewardConfig

FloatArray = npt.NDArray[np.float64]


def units_below_floor(demand: npt.ArrayLike, sales: npt.ArrayLike, floor: float) -> FloatArray:
    """Units each pair fell short of serving ``floor`` of its demand that day."""
    d = np.asarray(demand, dtype=np.float64)
    s = np.asarray(sales, dtype=np.float64)
    short: FloatArray = np.maximum(floor * d - s, 0.0)
    return short


def units_above_cover(on_hand: npt.ArrayLike, mu: npt.ArrayLike, cover_days: float) -> FloatArray:
    """End-of-day units above ``cover_days`` days of mean demand ``mu``."""
    stock = np.asarray(on_hand, dtype=np.float64)
    limit = cover_days * np.asarray(mu, dtype=np.float64)
    excess: FloatArray = np.maximum(stock - limit, 0.0)
    return excess


def shaping_cost(
    reward: RewardConfig | None,
    *,
    floor: float,
    demand: npt.ArrayLike,
    sales: npt.ArrayLike,
    on_hand: npt.ArrayLike,
    mu: npt.ArrayLike,
    unit_price: npt.ArrayLike,
) -> FloatArray:
    """Extra learning cost per pair for one day, in currency (0 when both terms are off).

    Args:
        reward: The penalty settings; None means both terms are off.
        floor: The store fill-rate floor (``env.floor``).
        demand: The day's demand per pair.
        sales: The day's sales per pair.
        on_hand: End-of-day stock per pair.
        mu: Mean daily demand per pair.
        unit_price: Price per pair.

    Returns:
        Shape (N,): the penalty to add to each pair's daily cost before scaling.
    """
    price = np.asarray(unit_price, dtype=np.float64)
    extra: FloatArray = np.zeros(price.shape, dtype=np.float64)
    if reward is None:
        return extra
    if reward.floor_breach_penalty > 0:
        extra += reward.floor_breach_penalty * price * units_below_floor(demand, sales, floor)
    if reward.excess_cover_penalty > 0:
        extra += (
            reward.excess_cover_penalty
            * price
            * units_above_cover(on_hand, mu, reward.excess_cover_days)
        )
    return extra
