"""Observation vector of a store-item pair (plan Section 2.2).

Quantities in units are divided by the pair's ``mu`` (mean de-censored daily demand
over training), so slow and fast sellers share one policy. :class:`FeatureSpec` names
every entry, gives its index, its scaling and its clip range. It is serialisable
(:meth:`FeatureSpec.to_dict`) so the inference handler can rebuild the same vector.

Features, in order:

==========================  ===================================================  ===========
Name                        Meaning and scaling                                  Range
==========================  ===================================================  ===========
``on_hand``                 recorded on-hand after today's arrivals / mu         [0, clip]
``transit_<j>``             units arriving in j days / mu, j = 1..max lead time  [0, clip]
``demand_mean_<w>``         mean de-censored demand of the last w days / mu      [0, clip]
``demand_std_<w>``          sample std of the same days / mu                     [0, clip]
``weekday_sin/cos``         sin/cos of 2 pi weekday / 7 (Monday = 0)             [-1, 1]
``month_sin/cos``           sin/cos of 2 pi (month - 1) / 12                     [-1, 1]
``event_<type>``            1 if an M5 event of that type is on today            {0, 1}
``snap``                    SNAP day in the pair's state                         {0, 1}
``price_change_vs_4wk``     price / trailing 4-week mean - 1                     [-c, c]
``store_<id>``              store one-hot (M5 stores)                            {0, 1}
``cat_<id>``                category one-hot                                     {0, 1}
``dept_<id>``               department one-hot                                   {0, 1}
``log_mu``                  natural log of mu                                    [-10, 10]
``lead_time_mean``          supplier lead-time mean / max lead time              [0, 1]
``lead_time_std``           supplier lead-time std / max lead time               [0, 1]
``on_time_rate``            supplier's share of on-time arrivals, recent window  [0, 1]
``warehouse_fill_ratio``    yesterday's allocated / requested units, chain-wide  [0, 1]
==========================  ===================================================  ===========
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from rl_inventory.config import Config
from rl_inventory.data import schema

FloatArray = npt.NDArray[np.float64]

LOG_MU_CLIP = 10.0
"""Bound on ``log(mu)``; covers mu from 4.5e-5 to 22,000 units/day."""


class ObservationError(ValueError):
    """Raised when a pair's ids are not in the feature vocabulary."""


@dataclass(frozen=True)
class Feature:
    """One entry of the observation vector."""

    name: str
    index: int
    scaling: str
    low: float
    high: float


@dataclass(frozen=True)
class FeatureSpec:
    """Layout of the observation vector.

    Attributes:
        features: Every feature in vector order.
        stores, categories, departments, event_types: One-hot vocabularies.
        n_transit_slots: In-transit slots (the longest possible lead time).
        demand_windows: Trailing demand windows in days.
    """

    features: tuple[Feature, ...]
    stores: tuple[str, ...]
    categories: tuple[str, ...]
    departments: tuple[str, ...]
    event_types: tuple[str, ...]
    n_transit_slots: int
    demand_windows: tuple[int, ...]

    @property
    def size(self) -> int:
        """Length of the observation vector."""
        return len(self.features)

    @property
    def names(self) -> list[str]:
        """Feature names in order."""
        return [f.name for f in self.features]

    @property
    def low(self) -> npt.NDArray[np.float32]:
        """Lower clip bounds."""
        return np.asarray([f.low for f in self.features], dtype=np.float32)

    @property
    def high(self) -> npt.NDArray[np.float32]:
        """Upper clip bounds."""
        return np.asarray([f.high for f in self.features], dtype=np.float32)

    def index(self, name: str) -> int:
        """Position of a feature by name."""
        return self.names.index(name)

    def block(self, prefix: str) -> slice:
        """Contiguous slice of the features whose names start with ``prefix``."""
        hits = [f.index for f in self.features if f.name.startswith(prefix)]
        return slice(hits[0], hits[-1] + 1)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form."""
        data = asdict(self)
        data["features"] = [asdict(f) for f in self.features]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FeatureSpec:
        """Inverse of :meth:`to_dict`."""
        return cls(
            features=tuple(Feature(**f) for f in data["features"]),
            stores=tuple(data["stores"]),
            categories=tuple(data["categories"]),
            departments=tuple(data["departments"]),
            event_types=tuple(data["event_types"]),
            n_transit_slots=int(data["n_transit_slots"]),
            demand_windows=tuple(int(w) for w in data["demand_windows"]),
        )


def build_feature_spec(config: Config) -> FeatureSpec:
    """Feature layout for the configured lead times, windows and the M5 vocabularies."""
    obs = config.env.observation
    clip = obs.scaled_clip
    slots = config.env.max_lead_time_days
    rows: list[tuple[str, str, float, float]] = [("on_hand", "units / mu", 0.0, clip)]
    rows += [(f"transit_{j}", "units / mu", 0.0, clip) for j in range(1, slots + 1)]
    for w in obs.demand_windows:
        rows.append((f"demand_mean_{w}", "units / mu", 0.0, clip))
        rows.append((f"demand_std_{w}", "units / mu", 0.0, clip))
    rows += [
        ("weekday_sin", "sin(2 pi weekday / 7)", -1.0, 1.0),
        ("weekday_cos", "cos(2 pi weekday / 7)", -1.0, 1.0),
        ("month_sin", "sin(2 pi (month - 1) / 12)", -1.0, 1.0),
        ("month_cos", "cos(2 pi (month - 1) / 12)", -1.0, 1.0),
    ]
    rows += [(f"event_{e}", "one-hot", 0.0, 1.0) for e in schema.M5_EVENT_TYPES]
    rows.append(("snap", "flag", 0.0, 1.0))
    c = obs.price_change_clip
    rows.append(("price_change_vs_4wk", "ratio - 1", -c, c))
    rows += [(f"store_{s}", "one-hot", 0.0, 1.0) for s in schema.M5_STORES]
    rows += [(f"cat_{s}", "one-hot", 0.0, 1.0) for s in schema.M5_CATEGORIES]
    rows += [(f"dept_{s}", "one-hot", 0.0, 1.0) for s in schema.M5_DEPARTMENTS]
    rows += [
        ("log_mu", "log(units/day)", -LOG_MU_CLIP, LOG_MU_CLIP),
        ("lead_time_mean", "days / max lead time", 0.0, 1.0),
        ("lead_time_std", "days / max lead time", 0.0, 1.0),
        ("on_time_rate", "share", 0.0, 1.0),
        ("warehouse_fill_ratio", "share", 0.0, 1.0),
    ]
    return FeatureSpec(
        features=tuple(Feature(n, i, s, lo, hi) for i, (n, s, lo, hi) in enumerate(rows)),
        stores=schema.M5_STORES,
        categories=schema.M5_CATEGORIES,
        departments=schema.M5_DEPARTMENTS,
        event_types=schema.M5_EVENT_TYPES,
        n_transit_slots=slots,
        demand_windows=tuple(obs.demand_windows),
    )


def _one_hot(values: npt.NDArray[np.str_], vocab: tuple[str, ...], kind: str) -> FloatArray:
    lookup = {v: i for i, v in enumerate(vocab)}
    unknown = sorted({str(v) for v in values} - lookup.keys())
    if unknown:
        msg = f"{kind} {unknown} not in the feature vocabulary {list(vocab)}"
        raise ObservationError(msg)
    out = np.zeros((len(values), len(vocab)))
    out[np.arange(len(values)), [lookup[str(v)] for v in values]] = 1.0
    return out


@dataclass(frozen=True)
class DayInputs:
    """Everything the observation needs on one day, for N pairs.

    Attributes:
        on_hand: Recorded on-hand after today's arrivals, shape (N,).
        pipeline: Units arriving in 1, 2, ... days, shape (N, n_transit_slots).
        recent_demand: De-censored demand of the last ``max(demand_windows)`` days,
            oldest first, shape (N, max window).
        weekday: Monday = 0.
        month: 1 to 12.
        events: Whether each event type occurs today, shape (E,).
        snap: Shape (N,).
        price_change: Shape (N,); NaN is treated as 0.
        lead_time_mean: Days.
        lead_time_std: Days.
        on_time_rate: Shape (N,).
        warehouse_fill_ratio: Yesterday's chain-wide fill ratio.
    """

    on_hand: npt.ArrayLike
    pipeline: npt.ArrayLike
    recent_demand: npt.ArrayLike
    weekday: int
    month: int
    events: npt.ArrayLike
    snap: npt.ArrayLike
    price_change: npt.ArrayLike
    lead_time_mean: float
    lead_time_std: float
    on_time_rate: npt.ArrayLike
    warehouse_fill_ratio: float


class ObservationBuilder:
    """Builds clipped observation vectors for a fixed set of pairs.

    The per-pair constants (one-hots and ``log(mu)``) are computed once.

    Args:
        spec: Feature layout.
        store_id, cat_id, dept_id: Ids of the N pairs.
        mu: Scale of each pair, units/day (must be positive).

    Raises:
        ObservationError: If an id is outside the vocabulary or a mu is not positive.
    """

    def __init__(
        self,
        spec: FeatureSpec,
        store_id: npt.NDArray[np.str_],
        cat_id: npt.NDArray[np.str_],
        dept_id: npt.NDArray[np.str_],
        mu: npt.ArrayLike,
    ) -> None:
        self.spec = spec
        self.mu = np.asarray(mu, dtype=np.float64)
        if np.any(~np.isfinite(self.mu)) or np.any(self.mu <= 0):
            msg = "mu must be positive and finite for every pair"
            raise ObservationError(msg)
        n = len(self.mu)
        self._static = np.zeros((n, spec.size))
        self._static[:, spec.block("store_")] = _one_hot(store_id, spec.stores, "store")
        self._static[:, spec.block("cat_")] = _one_hot(cat_id, spec.categories, "category")
        self._static[:, spec.block("dept_")] = _one_hot(dept_id, spec.departments, "department")
        self._static[:, spec.index("log_mu")] = np.log(self.mu)
        self._low = spec.low.astype(np.float64)
        self._high = spec.high.astype(np.float64)
        self._i = {name: spec.index(name) for name in spec.names}

    def build(self, day: DayInputs) -> npt.NDArray[np.float32]:
        """Observation matrix of shape (N, spec.size), clipped to the spec's ranges."""
        spec, i, mu = self.spec, self._i, self.mu
        obs = self._static.copy()
        obs[:, i["on_hand"]] = np.asarray(day.on_hand, dtype=np.float64) / mu
        pipeline = np.asarray(day.pipeline, dtype=np.float64)
        obs[:, spec.block("transit_")] = pipeline / mu[:, None]
        recent = np.asarray(day.recent_demand, dtype=np.float64)
        for w in spec.demand_windows:
            window = recent[:, -w:]
            obs[:, i[f"demand_mean_{w}"]] = window.mean(axis=1) / mu
            std = window.std(axis=1, ddof=1) if w > 1 else np.zeros(len(mu))
            obs[:, i[f"demand_std_{w}"]] = std / mu
        weekday_angle = 2 * np.pi * day.weekday / 7
        month_angle = 2 * np.pi * (day.month - 1) / 12
        obs[:, i["weekday_sin"]] = np.sin(weekday_angle)
        obs[:, i["weekday_cos"]] = np.cos(weekday_angle)
        obs[:, i["month_sin"]] = np.sin(month_angle)
        obs[:, i["month_cos"]] = np.cos(month_angle)
        obs[:, spec.block("event_")] = np.asarray(day.events, dtype=np.float64)[None, :]
        obs[:, i["snap"]] = np.asarray(day.snap, dtype=np.float64)
        change = np.nan_to_num(np.asarray(day.price_change, dtype=np.float64), nan=0.0)
        obs[:, i["price_change_vs_4wk"]] = change
        slots = spec.n_transit_slots
        obs[:, i["lead_time_mean"]] = day.lead_time_mean / slots
        obs[:, i["lead_time_std"]] = day.lead_time_std / slots
        obs[:, i["on_time_rate"]] = np.asarray(day.on_time_rate, dtype=np.float64)
        obs[:, i["warehouse_fill_ratio"]] = day.warehouse_fill_ratio
        clipped = np.clip(np.nan_to_num(obs, nan=0.0), self._low, self._high)
        result: npt.NDArray[np.float32] = clipped.astype(np.float32)
        return result
