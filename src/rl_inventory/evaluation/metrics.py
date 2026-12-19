"""Holdout metrics of one simulated run, and their confidence intervals (plan 4.3, 6, 7).

A run is summarised as a flat ``{name: value}`` dict so replications aggregate the same
way for every metric. Names use dots for structure:

* chain: ``total_cost``, ``holding_cost``, ``lost_sales_cost``, ``ordering_cost``,
  ``cumulative_reward``, ``fill_rate``, ``worst_store_fill_rate``, ``floor_breaches``,
  ``floor_shortfall_events``, ``orders_per_pair_week``, ``days_of_cover_held``,
  ``snap_fill_rate``, ``non_snap_fill_rate``, ``snap_gap_mean_abs``, ``snap_gap_max_abs``;
* per store: ``store.<id>.fill_rate``, ``store.<id>.snap_fill_rate``,
  ``store.<id>.non_snap_fill_rate``, ``store.<id>.snap_gap``;
* per segment (category x velocity, e.g. ``FOODS/medium``): ``segment.<key>.<metric>``
  for the cost components, ``fill_rate`` and ``orders_per_pair_week``;
* policy diagnostics, for policies that pick a days-of-cover target ``k``:
  ``action.share.<k>``, ``action.entropy_bits``, ``action.top_share``, ``action.top_k``,
  ``action.share_k0`` and ``action.share_kmax``; and ``fallback_share`` for a guarded
  policy.

The SNAP gap of a store is its SNAP-day fill rate minus its non-SNAP fill rate.
Fill rate is the share of de-censored demand that was sold: the customer-service
measure of plan Section 7 (``docs/evaluation.md``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
StrArray = npt.NDArray[np.str_]

DAYS_PER_WEEK = 7
COST_PARTS = ("holding_cost", "lost_sales_cost", "ordering_cost")
COST_KEYS = ("total_cost", *COST_PARTS)


@dataclass(frozen=True)
class Trajectory:
    """What a run recorded, arrays of shape (T, N) for T days and N pairs.

    Attributes:
        demand, sales, on_hand, orders, shipped: Units per pair-day; ``on_hand`` is
            the end-of-day stock, ``orders`` the requests and ``shipped`` what left
            the warehouse.
        holding_cost, lost_sales_cost, ordering_cost: Raw cost per pair-day.
        snap: Whether each pair-day was a SNAP day.
        store_id, cat_id, segment: Ids of each pair, shape (N,); ``segment`` is the
            velocity class (``slow``, ``medium``, ``fast``).
        mu, unit_price: Shape (N,); the learning reward is ``-cost / (mu * price)``.
        floor_breaches: Supplier smoothing events that broke a floor.
        floor_shortfall_events: Allocation days a store fell short of its floor.
        actions: Days-of-cover targets per pair-day, or None for unit policies.
        max_days_of_cover: Largest ``k``.
        fallback: Pair-days a guarded policy ran on its fallback, or None.
    """

    demand: IntArray
    sales: IntArray
    on_hand: IntArray
    orders: IntArray
    shipped: IntArray
    holding_cost: FloatArray
    lost_sales_cost: FloatArray
    ordering_cost: FloatArray
    snap: npt.NDArray[np.bool_]
    store_id: StrArray
    cat_id: StrArray
    segment: StrArray
    mu: FloatArray
    unit_price: FloatArray
    floor_breaches: int
    floor_shortfall_events: int
    max_days_of_cover: int
    actions: IntArray | None = None
    fallback: npt.NDArray[np.bool_] | None = None

    @property
    def n_days(self) -> int:
        """T."""
        return int(self.demand.shape[0])

    @property
    def n_pairs(self) -> int:
        """N."""
        return int(self.demand.shape[1])

    @property
    def total_cost(self) -> FloatArray:
        """Daily total cost per pair."""
        total: FloatArray = self.holding_cost + self.lost_sales_cost + self.ordering_cost
        return total

    @property
    def segment_key(self) -> StrArray:
        """``<category>/<velocity>`` of each pair."""
        keys: StrArray = np.char.add(np.char.add(self.cat_id.astype(str), "/"), self.segment)
        return keys


# --- building blocks --------------------------------------------------------------------


def fill_rate(demand: npt.ArrayLike, sales: npt.ArrayLike) -> float:
    """Sales / demand; 1 when there was no demand."""
    total = float(np.asarray(demand, dtype=np.float64).sum())
    sold = float(np.asarray(sales, dtype=np.float64).sum())
    return sold / total if total > 0 else 1.0


def cost_components(tr: Trajectory, pairs: npt.ArrayLike | None = None) -> dict[str, float]:
    """Total raw cost and its three parts, over ``pairs`` (all when None)."""
    cols = slice(None) if pairs is None else np.asarray(pairs)
    parts = {
        "holding_cost": float(tr.holding_cost[:, cols].sum()),
        "lost_sales_cost": float(tr.lost_sales_cost[:, cols].sum()),
        "ordering_cost": float(tr.ordering_cost[:, cols].sum()),
    }
    return {"total_cost": sum(parts.values()), **parts}


def orders_per_pair_week(tr: Trajectory, pairs: npt.ArrayLike | None = None) -> float:
    """Orders placed (requested or shipped, ADR-021) per pair per week."""
    cols = slice(None) if pairs is None else np.asarray(pairs)
    placed = (tr.orders[:, cols] > 0) | (tr.shipped[:, cols] > 0)
    pair_weeks = placed.shape[1] * tr.n_days / DAYS_PER_WEEK
    return float(placed.sum()) / pair_weeks if pair_weeks else 0.0


def cumulative_reward(tr: Trajectory) -> float:
    """Sum over days of the learning reward ``-cost / (mu * price)``, mean per pair."""
    scale = tr.mu * tr.unit_price
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(scale > 0, tr.total_cost / scale, 0.0)
    return -float(scaled.sum()) / tr.n_pairs if tr.n_pairs else 0.0


def days_of_cover_held(tr: Trajectory) -> float:
    """Mean end-of-day stock in days of ``mu`` over pair-days with ``mu > 0``."""
    positive = tr.mu > 0
    if not positive.any():
        return 0.0
    return float((tr.on_hand[:, positive] / tr.mu[positive]).mean())


def store_metrics(tr: Trajectory) -> dict[str, float]:
    """Fill rate per store, on SNAP and non-SNAP days, and the SNAP gap."""
    out: dict[str, float] = {}
    for store in sorted(set(tr.store_id.tolist())):
        cols = tr.store_id == store
        d, s, m = tr.demand[:, cols], tr.sales[:, cols], tr.snap[:, cols]
        snap, non_snap = fill_rate(d[m], s[m]), fill_rate(d[~m], s[~m])
        out[f"store.{store}.fill_rate"] = fill_rate(d, s)
        out[f"store.{store}.snap_fill_rate"] = snap
        out[f"store.{store}.non_snap_fill_rate"] = non_snap
        out[f"store.{store}.snap_gap"] = snap - non_snap
    return out


def segment_metrics(tr: Trajectory) -> dict[str, float]:
    """Cost components, fill rate and order frequency per category x velocity segment."""
    out: dict[str, float] = {}
    keys = tr.segment_key
    for key in sorted(set(keys.tolist())):
        cols = np.flatnonzero(keys == key)
        for name, value in cost_components(tr, cols).items():
            out[f"segment.{key}.{name}"] = value
        out[f"segment.{key}.fill_rate"] = fill_rate(tr.demand[:, cols], tr.sales[:, cols])
        out[f"segment.{key}.orders_per_pair_week"] = orders_per_pair_week(tr, cols)
    return out


def entropy_bits(counts: npt.ArrayLike) -> float:
    """Shannon entropy in bits of a histogram (0 for an empty one)."""
    c = np.asarray(counts, dtype=np.float64)
    total = c.sum()
    if total <= 0:
        return 0.0
    p = c[c > 0] / total
    return float(-(p * np.log2(p)).sum())


def action_diagnostics(actions: npt.ArrayLike, max_days_of_cover: int) -> dict[str, float]:
    """Histogram shares of ``k``, its entropy, the top action and the extremes.

    Flags a policy stuck on one action (high ``top_share``, low entropy) or hoarding
    (a large share at ``k = max_days_of_cover``).
    """
    k = np.asarray(actions, dtype=np.int64).ravel()
    counts = np.bincount(k, minlength=max_days_of_cover + 1)[: max_days_of_cover + 1]
    total = max(int(counts.sum()), 1)
    shares: FloatArray = np.asarray(counts, dtype=np.float64) / total
    out = {f"action.share.{i:02d}": float(v) for i, v in enumerate(shares)}
    out["action.entropy_bits"] = entropy_bits(counts)
    out["action.top_k"] = float(int(np.argmax(counts)))
    out["action.top_share"] = float(np.max(shares))
    out["action.share_k0"] = float(shares[0])
    out["action.share_kmax"] = float(shares[max_days_of_cover])
    return out


def run_metrics(tr: Trajectory) -> dict[str, float]:
    """Every metric of one run as a flat dict (see the module docstring)."""
    by_store = store_metrics(tr)
    rates = {k: v for k, v in by_store.items() if k.endswith(".fill_rate") and "snap" not in k}
    gaps = [v for k, v in by_store.items() if k.endswith(".snap_gap")]
    snap = tr.snap
    out: dict[str, float] = {
        **cost_components(tr),
        "cumulative_reward": cumulative_reward(tr),
        "fill_rate": fill_rate(tr.demand, tr.sales),
        "worst_store_fill_rate": min(rates.values()) if rates else 1.0,
        "floor_breaches": float(tr.floor_breaches),
        "floor_shortfall_events": float(tr.floor_shortfall_events),
        "orders_per_pair_week": orders_per_pair_week(tr),
        "days_of_cover_held": days_of_cover_held(tr),
        "snap_fill_rate": fill_rate(tr.demand[snap], tr.sales[snap]),
        "non_snap_fill_rate": fill_rate(tr.demand[~snap], tr.sales[~snap]),
        "snap_gap_mean_abs": float(np.mean(np.abs(gaps))) if gaps else 0.0,
        "snap_gap_max_abs": float(np.max(np.abs(gaps))) if gaps else 0.0,
        **by_store,
        **segment_metrics(tr),
    }
    if tr.actions is not None:
        out.update(action_diagnostics(tr.actions, tr.max_days_of_cover))
    if tr.fallback is not None:
        out["fallback_share"] = float(np.mean(tr.fallback)) if tr.fallback.size else 0.0
    return out


def cost_saving_pct(cost: float, best_cost: float) -> float:
    """Saving of ``cost`` against ``best_cost`` in percent (positive = cheaper)."""
    return 100.0 * (best_cost - cost) / best_cost if best_cost else 0.0


# --- replications -----------------------------------------------------------------------


@dataclass(frozen=True)
class Interval:
    """Mean of a metric over replications and its two-sided t confidence interval.

    ``low`` and ``high`` are NaN with fewer than two replications.
    """

    mean: float
    low: float
    high: float
    n: int

    @property
    def half_width(self) -> float:
        """Half the interval width (NaN if undefined)."""
        return (self.high - self.low) / 2.0

    def excludes_zero(self) -> bool:
        """Whether the whole interval lies on one side of 0."""
        return bool(self.low > 0 or self.high < 0)

    def to_dict(self) -> dict[str, float | int | None]:
        """JSON-ready form; an undefined bound is None."""

        def clean(v: float) -> float | None:
            return None if math.isnan(v) else v

        return {"mean": self.mean, "low": clean(self.low), "high": clean(self.high), "n": self.n}


def confidence_interval(values: Sequence[float] | npt.ArrayLike, level: float) -> Interval:
    """Mean and two-sided ``level`` t interval of ``values`` (one per replication).

    Raises:
        ValueError: If ``values`` is empty or ``level`` is not in (0, 1).
    """
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        msg = "no values"
        raise ValueError(msg)
    if not 0 < level < 1:
        msg = f"level must lie in (0, 1), got {level}"
        raise ValueError(msg)
    mean = float(x.mean())
    if x.size < 2:  # noqa: PLR2004
        return Interval(mean, math.nan, math.nan, int(x.size))
    sem = float(x.std(ddof=1)) / math.sqrt(x.size)
    t = float(stats.t.ppf(0.5 + level / 2.0, df=x.size - 1))
    return Interval(mean, mean - t * sem, mean + t * sem, int(x.size))


def summarize(runs: Sequence[Mapping[str, float]], level: float) -> dict[str, Interval]:
    """Interval of every metric present in all ``runs``."""
    if not runs:
        return {}
    keys = set(runs[0]).intersection(*runs[1:])
    return {k: confidence_interval([r[k] for r in runs], level) for k in sorted(keys)}


def paired_differences(
    runs: Sequence[Mapping[str, float]],
    reference: Sequence[Mapping[str, float]],
    level: float,
) -> dict[str, Interval]:
    """Interval of ``run - reference`` per metric, pairing replications in order.

    Raises:
        ValueError: If the two lists have different lengths.
    """
    if len(runs) != len(reference):
        msg = "paired runs need the same number of replications"
        raise ValueError(msg)
    if not runs:
        return {}
    keys = set(runs[0]).intersection(*runs[1:], *reference)
    return {
        k: confidence_interval([a[k] - b[k] for a, b in zip(runs, reference, strict=True)], level)
        for k in sorted(keys)
    }
