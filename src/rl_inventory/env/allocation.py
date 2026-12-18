"""Warehouse allocation with per-store fill-rate floors (plan Section 2.4).

This rule is fixed: it sits outside the learned policy, so retraining cannot change it.

For each item on each day, the warehouse holds ``C = warehouse_fill * sum_s q_s``. Each
store's floor is the order it needs to cover ``floor`` (90% in the base case) of its
forecast demand over the lead time plus one day, given what it holds:

``f_s = min(q_s, max(0, round(floor * D_hat_s^(L+1) - IP_s)))``

Three regimes, with ``T = floor(C)`` the whole units the warehouse can ship:

* ``T >= sum q``: every request ships in full.
* ``sum f <= T < sum q``: each store gets its floor, and the remaining ``T - sum f`` units
  are split in proportion to ``q_s - f_s``.
* ``T < sum f``: the floors are scaled down in proportion, and a
  :class:`FloorShortfall` is logged for review (ADR-017).

Fractions are rounded by the largest-remainder method, so the units shipped for an item
add up to exactly ``T`` (or ``sum q``) and no store gets more than it asked for. The
quotas are computed with integers, so the result is exact: a store whose floor fits
always gets at least its floor.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from rl_inventory.env.engine import AllocationContext

logger = logging.getLogger(__name__)

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]

CAPACITY_EPS = 1e-9
"""Tolerance when flooring ``C`` (so 0.95 * 20 counts as 19, not 18.999...)."""


@dataclass(frozen=True)
class FloorShortfall:
    """The warehouse could not cover every store's floor for an item on a day.

    Attributes:
        item_id: The item.
        day: Day of the episode.
        shortfall_units: ``sum f - floor(C)``.
        floor_units: ``sum f``.
        capacity_units: ``floor(C)``.
    """

    item_id: str
    day: int
    shortfall_units: int
    floor_units: int
    capacity_units: int


def round_half_up(values: npt.ArrayLike) -> IntArray:
    """Round to the nearest integer, halves up (ADR-001)."""
    rounded: IntArray = np.floor(np.asarray(values, dtype=np.float64) + 0.5).astype(np.int64)
    return rounded


def store_floors(requested: IntArray, context: AllocationContext, floor: float) -> IntArray:
    """Floor of each request: ``min(q, max(0, round(floor * D_hat^(L+1) - IP)))``.

    ``IP`` is the recorded on-hand plus in-transit stock before today's order (ADR-004).
    """
    need = round_half_up(floor * context.lead_time_demand - context.position)
    floors: IntArray = np.minimum(requested, np.maximum(need, 0))
    return floors


def group_codes(labels: npt.ArrayLike) -> tuple[npt.NDArray[np.str_], IntArray]:
    """Sorted unique labels and the code of each element."""
    names, codes = np.unique(np.asarray(labels).astype(str), return_inverse=True)
    return names, codes.astype(np.int64)


def allocate_groups(
    requested: npt.ArrayLike,
    floors: npt.ArrayLike,
    groups: npt.ArrayLike,
    fill_rate: float,
) -> tuple[IntArray, IntArray]:
    """Allocate warehouse stock within each group (an item across its stores).

    Args:
        requested: ``q`` per pair, non-negative integers.
        floors: ``f`` per pair, integers with ``0 <= f <= q``.
        groups: Integer group code per pair (0 .. n_groups - 1).
        fill_rate: ``C = fill_rate * sum q`` per group.

    Returns:
        Shipped units per pair, and the floor shortfall per group (0 when floors fit).

    Raises:
        ValueError: If inputs are negative, floors exceed requests, or fill_rate < 0.
    """
    q = np.asarray(requested, dtype=np.int64)
    f = np.asarray(floors, dtype=np.int64)
    g = np.asarray(groups, dtype=np.int64)
    if np.any(q < 0) or np.any(f < 0) or np.any(f > q) or fill_rate < 0:
        msg = "need 0 <= floors <= requested and a non-negative fill rate"
        raise ValueError(msg)
    n_groups = int(np.max(g)) + 1 if len(g) else 0
    total_q = np.bincount(g, weights=q, minlength=n_groups).astype(np.int64)
    total_f = np.bincount(g, weights=f, minlength=n_groups).astype(np.int64)
    capacity = np.floor(fill_rate * total_q + CAPACITY_EPS).astype(np.int64)
    full = capacity >= total_q
    floors_fit = ~full & (total_f <= capacity)
    short = ~full & ~floors_fit

    numer = np.zeros(len(q), dtype=np.int64)
    denom = np.ones(len(q), dtype=np.int64)
    base = q.copy()
    # Floors fit: f + (T - sum f) * (q - f) / sum(q - f).
    rows = floors_fit[g]
    spare = (capacity - total_f)[g]
    numer[rows] = spare[rows] * (q - f)[rows]
    denom[rows] = (total_q - total_f)[g][rows]
    base[rows] = f[rows] + numer[rows] // denom[rows]
    # Floors do not fit: T * f / sum f.
    rows_s = short[g]
    numer[rows_s] = capacity[g][rows_s] * f[rows_s]
    denom[rows_s] = total_f[g][rows_s]
    base[rows_s] = numer[rows_s] // denom[rows_s]

    remainder = np.where(full[g], 0, numer % denom)
    shipped_so_far = np.bincount(g, weights=base, minlength=n_groups).astype(np.int64)
    leftover = np.where(full, 0, capacity - shipped_so_far)
    order = np.lexsort((np.arange(len(q)), -remainder, g))
    sorted_groups = g[order]
    first = np.searchsorted(sorted_groups, np.arange(n_groups))
    rank = np.arange(len(q)) - first[sorted_groups]
    bonus = np.zeros(len(q), dtype=np.int64)
    bonus[order] = (rank < leftover[sorted_groups]).astype(np.int64)
    shipped: IntArray = base + bonus
    shortfall: IntArray = np.where(short, total_f - capacity, 0).astype(np.int64)
    return shipped, shortfall


def largest_remainder(total: int, weights: npt.ArrayLike, caps: npt.ArrayLike) -> IntArray:
    """Split ``total`` whole units in proportion to ``weights``, at most ``caps`` each.

    Fractional quotas are rounded by the largest-remainder method. Units a capped entry
    cannot take are re-split among the others. Entries with zero weight receive units
    only when every entry with room has zero weight (then the split is even).

    Returns:
        Integer units per entry summing to ``min(total, sum(caps))``.
    """
    w = np.clip(np.asarray(weights, dtype=np.float64), 0.0, None)
    cap = np.maximum(np.asarray(caps, dtype=np.int64), 0)
    alloc = np.zeros(len(cap), dtype=np.int64)
    remaining = int(min(max(total, 0), int(cap.sum())))
    index = np.arange(len(cap))
    while remaining > 0:
        room = cap - alloc
        active = room > 0
        share = np.where(active, w, 0.0)
        if share.sum() <= 0:
            share = active.astype(np.float64)
        quota = remaining * share / share.sum()
        base = np.minimum(np.floor(quota).astype(np.int64), room)
        alloc += base
        remaining -= int(base.sum())
        if remaining == 0:
            break
        frac = quota - np.floor(quota)
        order = np.lexsort((index, -frac))
        candidates = order[(cap - alloc)[order] > 0]
        take = candidates[:remaining]
        alloc[take] += 1
        remaining -= len(take)
    return alloc


@dataclass
class WarehouseAllocator:
    """Allocation hook for :class:`~rl_inventory.env.engine.InventoryEngine` (step 4).

    Args:
        floor: Fill-rate floor (``env.floor``: 0.90, 0.925 or 0.95).

    Attributes:
        events: Every :class:`FloorShortfall` so far.
        last_floors: Floors of the most recent day, per pair.
    """

    floor: float
    events: list[FloorShortfall] = field(default_factory=list)
    last_floors: IntArray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    _groups: tuple[object, npt.NDArray[np.str_], IntArray] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not 0 <= self.floor <= 1:
            msg = "floor must lie in [0, 1]"
            raise ValueError(msg)

    def _codes(self, item_id: npt.NDArray[np.str_]) -> tuple[npt.NDArray[np.str_], IntArray]:
        """Item codes, cached while the engine passes the same id array."""
        if self._groups is None or self._groups[0] is not item_id:
            names, codes = group_codes(item_id)
            self._groups = (item_id, names, codes)
        return self._groups[1], self._groups[2]

    def __call__(self, requested: IntArray, context: AllocationContext) -> IntArray:
        """Ship units for one day; log a :class:`FloorShortfall` per short item."""
        names, codes = self._codes(context.item_id)
        floors = store_floors(requested, context, self.floor)
        shipped, shortfall = allocate_groups(requested, floors, codes, context.warehouse_fill_rate)
        self.last_floors = floors
        for code in np.flatnonzero(shortfall > 0):
            in_item = codes == code
            event = FloorShortfall(
                item_id=str(names[code]),
                day=context.day,
                shortfall_units=int(shortfall[code]),
                floor_units=int(floors[in_item].sum()),
                capacity_units=int(shipped[in_item].sum()),
            )
            self.events.append(event)
            logger.debug("floor shortfall: %s", event)
        return shipped

    def reset(self) -> None:
        """Clear the event log (at the start of an episode)."""
        self.events.clear()
        self.last_floors = np.zeros(0, dtype=np.int64)
