"""Supplier order smoothing (plan Section 2.4).

This rule is fixed: it sits outside the learned policy, so retraining cannot change it.
It runs after allocation, on the units each supplier ships each day.

The rolling total ``Q_7d`` of a supplier (today plus the 6 days before) must stay within
``[1 - cap, 1 + cap] * Q_prev``, where ``Q_prev`` is the total of the 7 days before
those. With ``P6`` the units of the last 6 days and ``A`` today's allocated units:

* Above the band (``P6 + A > (1 + cap) * Q_prev``): every shipment of that supplier's
  items is scaled down in proportion, so the day's total is
  ``floor((1 + cap) * Q_prev - P6)``.
* Below the band (``P6 + A < (1 - cap) * Q_prev``): the gap ``S`` is spread over the
  following ``window_days`` days. Each of those days the supplier must ship at least
  ``ceil(remaining gap / days left)`` units on top of what allocation granted. The extra
  units go to the supplier's store-items in proportion to their forecast demand, and no
  pair is pushed above ``max_days_of_cover`` days of cover (docs/design/decisions.md,
  ADR-019).

The band applies only once ``warmup_days`` of order history exist, and only to a
supplier that shipped something in the previous window (a zero band would stop it for
good). Suppliers in ``cap_lifted`` (flagged by shock detection or a planner, Section 4.4)
are not capped.
If scaling pushes a store-item below its allocation floor, a :class:`FloorBreach` is
logged; neither rule is undone.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from rl_inventory.config import Config
from rl_inventory.env.allocation import group_codes, largest_remainder, store_floors
from rl_inventory.env.engine import AllocationContext

logger = logging.getLogger(__name__)

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]

BAND_EPS = 1e-9
"""Tolerance when rounding band limits, so 1.25 * 80 counts as 100."""


@dataclass(frozen=True)
class FloorBreach:
    """Smoothing shipped a store-item less than its allocation floor.

    Attributes:
        item_id, store_id, supplier_id: The pair and its supplier.
        day: Day of the episode.
        floor_units: The allocation floor ``f``.
        allocated_units: What allocation granted.
        shipped_units: What left the warehouse after smoothing.
    """

    item_id: str
    store_id: str
    supplier_id: str
    day: int
    floor_units: int
    allocated_units: int
    shipped_units: int


@dataclass
class SmoothingTotals:
    """Episode totals of the smoothing rule, in units.

    Attributes:
        cut: Units removed by the upper band.
        added: Units added by the lower band.
        unplaced: Lower-band units that did not fit under the cover limit.
        upper_days: Supplier-days scaled down.
        lower_plans: Lower-band spreading plans started.
    """

    cut: int = 0
    added: int = 0
    unplaced: int = 0
    upper_days: int = 0
    lower_plans: int = 0


class SupplierSmoother:
    """Smoothing hook for :class:`~rl_inventory.env.engine.InventoryEngine`.

    One instance follows one episode: it keeps each supplier's daily shipped totals.

    Args:
        cap: Allowed relative change of the rolling total; None disables the band.
        window_days: Length of the rolling window (7).
        warmup_days: Days of history before the band applies (14).
        floor: Allocation floor, to detect breaches.
        cap_lifted: Suppliers not capped.

    Attributes:
        events: Every :class:`FloorBreach` so far.
        totals: Units cut and added so far.
        cap_lifted: Suppliers not capped; may change during the episode.
    """

    def __init__(
        self,
        *,
        cap: float | None,
        window_days: int,
        warmup_days: int,
        floor: float,
        cap_lifted: Iterable[str] = (),
    ) -> None:
        if cap is not None and cap < 0:
            msg = "cap must be non-negative"
            raise ValueError(msg)
        if window_days < 1 or warmup_days < 2 * window_days - 1:
            msg = "need window_days >= 1 and warmup_days >= 2 * window_days - 1"
            raise ValueError(msg)
        self.cap = cap
        self.window_days = window_days
        self.warmup_days = warmup_days
        self.floor = floor
        self.cap_lifted: set[str] = set(cap_lifted)
        self.events: list[FloorBreach] = []
        self.totals = SmoothingTotals()
        self.days_seen = 0
        self._history: list[FloatArray] = []
        self._groups: tuple[object, npt.NDArray[np.str_], list[IntArray]] | None = None
        self._owed = np.zeros(0)
        self._days_left = np.zeros(0, dtype=np.int64)

    @classmethod
    def from_config(cls, config: Config, cap_lifted: Iterable[str] = ()) -> SupplierSmoother:
        """Smoother with ``env.smoothing``; ``enabled: false`` means no cap."""
        sm = config.env.smoothing
        return cls(
            cap=sm.cap if sm.enabled else None,
            window_days=sm.window_days,
            warmup_days=sm.warmup_days,
            floor=config.env.floor,
            cap_lifted=cap_lifted,
        )

    def _suppliers(
        self, supplier_id: npt.NDArray[np.str_]
    ) -> tuple[npt.NDArray[np.str_], list[IntArray]]:
        """Supplier names and the rows of each, cached while the id array is the same."""
        if self._groups is None or self._groups[0] is not supplier_id:
            names, codes = group_codes(supplier_id)
            rows = [np.flatnonzero(codes == c) for c in range(len(names))]
            self._groups = (supplier_id, names, rows)
            if len(self._owed) != len(names):
                self._owed = np.zeros(len(names))
                self._days_left = np.zeros(len(names), dtype=np.int64)
        return self._groups[1], self._groups[2]

    def bands(self) -> tuple[FloatArray, FloatArray, FloatArray] | None:
        """``P6``, lower and upper limits on ``P6 + today`` per supplier; None in warm-up."""
        if self.cap is None or self.days_seen < self.warmup_days:
            return None
        w = self.window_days
        recent = np.stack(self._history[-(2 * w - 1) :])
        p6: FloatArray = recent[w:].sum(axis=0)
        prev: FloatArray = recent[:w].sum(axis=0)
        return p6, (1.0 - self.cap) * prev, (1.0 + self.cap) * prev

    def __call__(
        self, allocated: IntArray, requested: IntArray, context: AllocationContext
    ) -> IntArray:
        """Final shipments of one day; logs a :class:`FloorBreach` per pair below its floor."""
        names, rows_of = self._suppliers(context.supplier_id)
        shipped: IntArray = allocated.astype(np.int64).copy()
        bands = self.bands()
        if bands is not None:
            p6, lower, upper = bands
            room = np.maximum(context.cover_limit - allocated, 0)
            for s, rows in enumerate(rows_of):
                if str(names[s]) in self.cap_lifted or upper[s] <= 0:
                    # Lifted, or nothing shipped in the previous window: no band (ADR-019).
                    self._owed[s], self._days_left[s] = 0.0, 0
                    continue
                shipped[rows] = self._smooth_supplier(
                    s,
                    allocated[rows],
                    context.forecast_mean[rows],
                    room[rows],
                    p6=float(p6[s]),
                    lower=float(lower[s]),
                    upper=float(upper[s]),
                )
        self._remember(shipped, rows_of)
        self._log_breaches(shipped, allocated, requested, context, groups=(names, rows_of))
        return shipped

    def _smooth_supplier(
        self,
        s: int,
        allocated: IntArray,
        forecast: FloatArray,
        room: IntArray,
        *,
        p6: float,
        lower: float,
        upper: float,
    ) -> IntArray:
        """One supplier's shipments for today."""
        total = int(allocated.sum())
        top = max(math.floor(upper - p6 + BAND_EPS), 0)
        if total > top:
            self.totals.cut += total - top
            self.totals.upper_days += 1
            self._owed[s], self._days_left[s] = 0.0, 0
            return largest_remainder(top, allocated, allocated)
        if self._days_left[s] == 0 and p6 + total < lower - BAND_EPS:
            self._owed[s] = lower - (p6 + total)
            self._days_left[s] = self.window_days
            self.totals.lower_plans += 1
        if self._days_left[s] == 0:
            same: IntArray = allocated.copy()
            return same
        due = math.ceil(self._owed[s] / self._days_left[s] - BAND_EPS)
        want = min(due, top - total)
        extra = largest_remainder(want, forecast, room)
        placed = int(extra.sum())
        self.totals.added += placed
        self.totals.unplaced += due - placed
        self._owed[s] = max(self._owed[s] - due, 0.0)
        self._days_left[s] = 0 if self._owed[s] <= 0 else self._days_left[s] - 1
        out: IntArray = allocated + extra
        return out

    def _remember(self, shipped: IntArray, rows_of: list[IntArray]) -> None:
        """Append today's supplier totals to the history."""
        totals = np.asarray([float(shipped[rows].sum()) for rows in rows_of])
        self._history.append(totals)
        del self._history[: -(2 * self.window_days - 1)]
        self.days_seen += 1

    def _log_breaches(
        self,
        shipped: IntArray,
        allocated: IntArray,
        requested: IntArray,
        context: AllocationContext,
        *,
        groups: tuple[npt.NDArray[np.str_], list[IntArray]],
    ) -> None:
        """Log pairs that smoothing pushed below their allocation floor."""
        names, rows_of = groups
        floors = store_floors(requested, context, self.floor)
        hit = np.flatnonzero((shipped < floors) & (shipped < allocated))
        if len(hit) == 0:
            return
        supplier = np.empty(len(shipped), dtype=object)
        for s, rows in enumerate(rows_of):
            supplier[rows] = str(names[s])
        for i in hit:
            event = FloorBreach(
                item_id=str(context.item_id[i]),
                store_id=str(context.store_id[i]),
                supplier_id=str(supplier[i]),
                day=context.day,
                floor_units=int(floors[i]),
                allocated_units=int(allocated[i]),
                shipped_units=int(shipped[i]),
            )
            self.events.append(event)
            logger.debug("floor breach: %s", event)
