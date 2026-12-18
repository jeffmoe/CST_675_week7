"""Episode metrics of one simulated world (plan Sections 4.3, 6.1 and 2.7).

:func:`world_metrics` summarises an episode the way the validation gate reads it: raw
cost and its components, fill rate per store and of the worst-served store, floor
events from the fixed rules, order frequency and fill rate on SNAP and non-SNAP days.
:func:`floor_proxy_report` sets each store's realized fill rate beside the configured
floor, the check of the floor proxy in plan Section 2.7.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from rl_inventory.env.allocation import WarehouseAllocator
from rl_inventory.env.engine import InventoryEngine
from rl_inventory.env.smoothing import SupplierSmoother

DAYS_PER_WEEK = 7


def _rate(demand: npt.NDArray[np.int64], sales: npt.NDArray[np.int64]) -> float:
    total = int(demand.sum())
    return float(sales.sum()) / total if total else 1.0


def snap_fill_rates(engine: InventoryEngine) -> dict[str, dict[str, float]]:
    """Fill rate on SNAP and non-SNAP days, chain-wide (``all``) and per store."""
    days = slice(0, engine.day)
    demand, sales = engine.trace.demand[days], engine.trace.sales[days]
    snap = engine.inputs.snap[:, days].T > 0
    stores = engine.inputs.store_id
    out: dict[str, dict[str, float]] = {
        "all": {
            "snap": _rate(demand[snap], sales[snap]),
            "non_snap": _rate(demand[~snap], sales[~snap]),
        }
    }
    for store in np.unique(stores):
        cols = stores == store
        d, s, m = demand[:, cols], sales[:, cols], snap[:, cols]
        out[str(store)] = {"snap": _rate(d[m], s[m]), "non_snap": _rate(d[~m], s[~m])}
    return out


def world_metrics(
    engine: InventoryEngine,
    allocator: WarehouseAllocator,
    smoother: SupplierSmoother | None,
) -> dict[str, Any]:
    """Summary of the days simulated so far in one world.

    Keys: ``days``, ``total_cost``, ``holding_cost``, ``lost_sales_cost``,
    ``ordering_cost`` (raw currency), ``fill_rate``, ``fill_rate_by_store``,
    ``worst_store``, ``worst_store_fill_rate``, ``floor``, ``stores_below_floor``,
    ``floor_breaches``, ``floor_shortfall_events``, ``floor_shortfall_units``,
    ``orders_per_pair_week``, ``snap_fill_rate``, ``non_snap_fill_rate``,
    ``snap_fill_rate_by_store``, ``smoothing_units_cut``, ``smoothing_units_added``,
    ``warehouse_fill_rate``.
    """
    days = slice(0, engine.day)
    tr = engine.trace
    by_store = engine.fill_rate_by_store()
    worst = min(by_store, key=lambda s: by_store[s])
    placed = (tr.orders[days] > 0) | (tr.shipped[days] > 0)
    pair_weeks = engine.inputs.n_pairs * engine.day / DAYS_PER_WEEK
    snap = snap_fill_rates(engine)
    return {
        "days": engine.day,
        "total_cost": float(tr.total_cost[days].sum()),
        "holding_cost": float(tr.holding_cost[days].sum()),
        "lost_sales_cost": float(tr.lost_sales_cost[days].sum()),
        "ordering_cost": float(tr.ordering_cost[days].sum()),
        "fill_rate": engine.fill_rate(),
        "fill_rate_by_store": by_store,
        "worst_store": worst,
        "worst_store_fill_rate": by_store[worst],
        "floor": allocator.floor,
        "stores_below_floor": sorted(s for s, r in by_store.items() if r < allocator.floor),
        "floor_breaches": 0 if smoother is None else len(smoother.events),
        "floor_shortfall_events": len(allocator.events),
        "floor_shortfall_units": sum(e.shortfall_units for e in allocator.events),
        "orders_per_pair_week": float(placed.sum()) / pair_weeks if pair_weeks else 0.0,
        "snap_fill_rate": snap["all"]["snap"],
        "non_snap_fill_rate": snap["all"]["non_snap"],
        "snap_fill_rate_by_store": {k: v for k, v in snap.items() if k != "all"},
        "smoothing_units_cut": 0 if smoother is None else smoother.totals.cut,
        "smoothing_units_added": 0 if smoother is None else smoother.totals.added,
        "warehouse_fill_rate": engine.params.warehouse_fill_rate,
    }


@dataclass(frozen=True)
class FloorProxyRow:
    """One store's realized fill rate against the configured floor.

    Attributes:
        store_id: The store.
        fill_rate: Realized sales / demand.
        floor: Configured floor.
        gap: ``fill_rate - floor`` (negative below the floor).
    """

    store_id: str
    fill_rate: float
    floor: float
    gap: float

    @property
    def meets_floor(self) -> bool:
        """Whether the realized fill rate reaches the floor."""
        return self.gap >= 0


def floor_proxy_report(fill_rate_by_store: dict[str, float], floor: float) -> list[FloorProxyRow]:
    """Realized fill rate per store beside the floor, worst store first (plan 2.7)."""
    rows = [FloorProxyRow(s, r, floor, r - floor) for s, r in fill_rate_by_store.items()]
    return sorted(rows, key=lambda row: (row.gap, row.store_id))
