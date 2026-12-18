"""Vectorised inventory simulator for N store-item pairs (plan Sections 2.1 to 2.6).

Each day follows plan Section 2.1 in this order:

1. Orders due today arrive and are added to on-hand.
2. The observation is built (:meth:`InventoryEngine.observe`).
3. Each action ``k`` in ``{0, ..., 21}`` becomes an order
   ``q = max(0, round(k * mu_hat - IP))`` with ``IP`` = on-hand + in-transit and
   ``mu_hat`` the demand model's mean for the day (plan 2.3).
4. An allocation hook receives the requested ``q`` and returns the allocated quantities
   (identity by default; :class:`~rl_inventory.env.allocation.WarehouseAllocator` applies
   the floor rule of plan 2.4). A smoothing hook then adjusts them per supplier
   (:class:`~rl_inventory.env.smoothing.SupplierSmoother`); none by default.
5. Demand ``D`` is drawn; ``S = min(D, I + A)``, ``U = D - S``, ``I_{t+1} = I + A - S``
   (plan 2.5).
6. Holding, lost-sales and ordering costs are charged (plan 2.6).

Steps 3 to 6 happen in :meth:`InventoryEngine.step`, which then runs step 1 of the next
day, so the next :meth:`~InventoryEngine.observe` is ready. Policies that order in units
(the baselines of plan 3.4) use :meth:`InventoryEngine.step_quantities` instead of step 3;
both paths go through the same allocation and smoothing rules.

A shipped order has lead time ``L = base`` days, or with probability ``late_rate``
``L = base + d`` with ``d`` uniform on ``{late_delay_min_days, ..., late_delay_max_days}``.
It arrives at the start of day ``t + L``. In-transit stock is a fixed-length pipeline:
slot ``j`` holds the units arriving in ``j + 1`` days. ``EngineInputs.fixed_delay`` can
fix the extra days instead, so several runs see the same lead times (common random
numbers for tuning).

With record noise on (plan Section 5), the observation and the order rule see a
recorded on-hand that may differ from the truth; the true on-hand drives sales.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from rl_inventory.config import Config
from rl_inventory.demand.forecast import sample_demand
from rl_inventory.env.costs import DailyCost, UnitCosts, daily_cost, unit_costs
from rl_inventory.env.observation import DayInputs, FeatureSpec, ObservationBuilder
from rl_inventory.env.panel import PairPanel
from rl_inventory.env.scenario import EpisodeParams, Scenario
from rl_inventory.policies.base import PolicyContext, PolicyError, days_of_cover_quantities

logger = logging.getLogger(__name__)

IntArray = npt.NDArray[np.int64]
FloatArray = npt.NDArray[np.float64]
DemandSource = Literal["model", "replay"]


class EngineError(ValueError):
    """Raised on invalid actions, allocations or inputs, or stepping a finished episode."""


@dataclass(frozen=True)
class AllocationContext:
    """What an allocation rule may look at on the day it runs.

    Attributes:
        day: Day of the episode, from 0.
        on_hand: True on-hand after today's arrivals, shape (N,).
        pipeline: In-transit units by days until arrival, shape (N, slots).
        forecast_mean: ``mu_hat`` for today, shape (N,).
        store_id: Store of each pair, shape (N,).
        supplier_id: Supplier of each pair, shape (N,).
        warehouse_fill_rate: Share of requests the warehouse can fill this episode.
        recorded_on_hand: On-hand as the records show it (the order rule's view), (N,).
        item_id: Item of each pair, shape (N,).
        lead_time_demand: ``D_hat^(L+1)``, forecast demand over today and the next
            ``L`` days (``L`` = base lead time), shape (N,) (ADR-018).
        max_days_of_cover: Largest days-of-cover target; no rule may push a pair's
            inventory position above ``max_days_of_cover * mu_hat``.
    """

    day: int
    on_hand: IntArray
    pipeline: IntArray
    forecast_mean: FloatArray
    store_id: npt.NDArray[np.str_]
    supplier_id: npt.NDArray[np.str_]
    warehouse_fill_rate: float
    recorded_on_hand: IntArray
    item_id: npt.NDArray[np.str_]
    lead_time_demand: FloatArray
    max_days_of_cover: int

    @property
    def position(self) -> IntArray:
        """Inventory position before today's order: recorded on-hand plus in transit."""
        ip: IntArray = self.recorded_on_hand + self.pipeline.sum(axis=1)
        return ip

    @property
    def cover_limit(self) -> IntArray:
        """Most units a pair may receive today: ``floor(max_k * mu_hat) - IP``, at least 0."""
        cap = np.floor(self.max_days_of_cover * self.forecast_mean + 1e-9).astype(np.int64)
        limit: IntArray = np.maximum(cap - self.position, 0)
        return limit


AllocationHook = Callable[[IntArray, AllocationContext], npt.ArrayLike]
"""Receives the requested orders and returns the shipped quantities, 0 <= shipped <= q."""


SmoothingHook = Callable[[IntArray, IntArray, AllocationContext], npt.ArrayLike]
"""Receives the allocated and requested orders and returns the final shipments.

A smoothing rule may ship less than allocated, or more, up to
``max(allocated, context.cover_limit)``.
"""


def identity_allocation(requested: IntArray, context: AllocationContext) -> IntArray:
    """Ship every request in full (no warehouse limit)."""
    del context
    shipped: IntArray = requested.copy()
    return shipped


@dataclass(frozen=True)
class EngineSettings:
    """Fixed simulator settings (from the config).

    Attributes:
        max_days_of_cover: Largest action ``k``.
        n_slots: In-transit pipeline length (the longest possible lead time).
        initial_cover_days: Starting on-hand in days of ``mu``.
        noise_enabled: Whether on-hand records are noisy.
        noise_probability: Share of pair-days with a wrong record.
        noise_max_relative_error: Largest relative record error.
        on_time_window_days: Window of the supplier on-time rate.
        fixed_order_cost: ``K``; 0 while uncalibrated.
        days_per_year: For the daily holding rate.
    """

    max_days_of_cover: int
    n_slots: int
    initial_cover_days: float
    noise_enabled: bool
    noise_probability: float
    noise_max_relative_error: float
    on_time_window_days: int
    fixed_order_cost: float
    days_per_year: int

    @classmethod
    def from_config(cls, config: Config) -> EngineSettings:
        """Settings of ``config``; an uncalibrated ``K`` (None) counts as 0."""
        env, noise = config.env, config.env.record_noise
        k = config.costs.fixed_order_cost
        return cls(
            max_days_of_cover=env.max_days_of_cover,
            n_slots=env.max_lead_time_days,
            initial_cover_days=env.initial_cover_days,
            noise_enabled=noise.enabled,
            noise_probability=noise.probability,
            noise_max_relative_error=noise.max_relative_error,
            on_time_window_days=env.observation.on_time_window_days,
            fixed_order_cost=0.0 if k is None else k,
            days_per_year=config.costs.days_per_year,
        )


@dataclass(frozen=True)
class EngineInputs:
    """Demand and calendar inputs of one episode for N pairs over T days.

    Attributes:
        dates: The T simulated days, ``datetime64[D]``.
        forecast_mean: ``mu_hat``, shape (N, T).
        dispersion: Negative binomial ``alpha``, shape (N, T).
        demand_multiplier: Shock multiplier on mean demand, shape (T,).
        snap, price_change: Shape (N, T).
        events: Shape (T, E).
        history: De-censored demand of the days before the episode, shape (N, H).
        mu: Shape (N,).
        unit_price: Shape (N,).
        store_id, cat_id, dept_id, supplier_id, item_id: Shape (N,).
        fixed_demand: If given, used instead of sampling, shape (N, T).
        fixed_delay: If given, the extra lead-time days of an order shipped on each
            pair-day (0 = on time), used instead of drawing lateness, shape (N, T).
    """

    dates: npt.NDArray[np.datetime64]
    forecast_mean: FloatArray
    dispersion: FloatArray
    demand_multiplier: FloatArray
    snap: FloatArray
    price_change: FloatArray
    events: npt.NDArray[np.bool_]
    history: FloatArray
    mu: FloatArray
    unit_price: FloatArray
    store_id: npt.NDArray[np.str_]
    cat_id: npt.NDArray[np.str_]
    dept_id: npt.NDArray[np.str_]
    supplier_id: npt.NDArray[np.str_]
    item_id: npt.NDArray[np.str_]
    fixed_demand: IntArray | None = None
    fixed_delay: IntArray | None = None

    @property
    def n_pairs(self) -> int:
        """N."""
        return len(self.mu)

    @property
    def n_days(self) -> int:
        """T."""
        return len(self.dates)

    @classmethod
    def from_panel(
        cls,
        panel: PairPanel,
        scenario: Scenario,
        history_days: int,
        demand_source: DemandSource = "model",
    ) -> EngineInputs:
        """Slice a panel for one episode.

        ``demand_source="replay"`` replays historical de-censored demand (rounded)
        instead of sampling from the model.

        Raises:
            EngineError: If the episode does not fit the panel.
        """
        s, t = scenario.start, scenario.length
        if s - history_days < 0 or s + t > panel.n_days:
            msg = f"episode columns {s - history_days}..{s + t - 1} fall outside the panel"
            raise EngineError(msg)
        window = slice(s, s + t)
        fixed = None
        if demand_source == "replay":
            fixed = np.rint(np.nan_to_num(panel.demand[:, window])).astype(np.int64)
        return cls(
            dates=panel.dates[window],
            forecast_mean=panel.forecast_mean[:, window],
            dispersion=panel.dispersion[:, window],
            demand_multiplier=scenario.demand_multipliers(),
            snap=panel.snap[:, window],
            price_change=panel.price_change[:, window],
            events=panel.events[window],
            history=np.nan_to_num(panel.demand[:, s - history_days : s]),
            mu=panel.mu,
            unit_price=panel.unit_price,
            store_id=panel.store_id,
            cat_id=panel.cat_id,
            dept_id=panel.dept_id,
            supplier_id=panel.supplier_id,
            item_id=panel.item_id,
            fixed_demand=fixed,
        )


@dataclass
class Trace:
    """Per-day, per-pair record of an episode; arrays have shape (T, N).

    ``orders`` are the requests ``q``, ``allocated`` what the allocation rule granted and
    ``shipped`` what left the warehouse after smoothing.
    """

    demand: IntArray
    sales: IntArray
    lost: IntArray
    on_hand: IntArray
    orders: IntArray
    allocated: IntArray
    shipped: IntArray
    arrivals: IntArray
    holding_cost: FloatArray
    lost_sales_cost: FloatArray
    ordering_cost: FloatArray

    @classmethod
    def empty(cls, n_days: int, n_pairs: int) -> Trace:
        """Zero-filled trace."""
        shape = (n_days, n_pairs)

        def ints() -> IntArray:
            return np.zeros(shape, dtype=np.int64)

        def floats() -> FloatArray:
            return np.zeros(shape, dtype=np.float64)

        return cls(
            demand=ints(),
            sales=ints(),
            lost=ints(),
            on_hand=ints(),
            orders=ints(),
            allocated=ints(),
            shipped=ints(),
            arrivals=ints(),
            holding_cost=floats(),
            lost_sales_cost=floats(),
            ordering_cost=floats(),
        )

    @property
    def total_cost(self) -> FloatArray:
        """Daily total cost per pair, shape (T, N)."""
        total: FloatArray = self.holding_cost + self.lost_sales_cost + self.ordering_cost
        return total


@dataclass(frozen=True)
class StepResult:
    """Outcome of one simulated day.

    Attributes:
        cost: Cost components per pair.
        demand, sales, lost, orders, allocated, shipped: Per pair, shape (N,).
        done: Whether the episode has ended.
    """

    cost: DailyCost
    demand: IntArray
    sales: IntArray
    lost: IntArray
    orders: IntArray
    allocated: IntArray
    shipped: IntArray
    done: bool


@dataclass
class Counters:
    """Episode totals: orders placed, how many were late, units not shipped."""

    orders_placed: int = 0
    orders_late: int = 0
    shortfall_units: int = 0


def _check_setup(
    inputs: EngineInputs, params: EpisodeParams, settings: EngineSettings, spec: FeatureSpec
) -> None:
    """Raise :class:`EngineError` if the inputs, settings and spec do not fit together."""
    if params.base_lead_days + params.late_delay_max_days > settings.n_slots:
        msg = "the pipeline is shorter than the longest lead time"
        raise EngineError(msg)
    if inputs.fixed_delay is not None and (
        np.any(inputs.fixed_delay < 0)
        or np.any(params.base_lead_days + inputs.fixed_delay > settings.n_slots)
    ):
        msg = "fixed delays must be non-negative and fit the pipeline"
        raise EngineError(msg)
    if spec.n_transit_slots != settings.n_slots:
        msg = "the feature spec and the engine disagree on the number of transit slots"
        raise EngineError(msg)
    if inputs.history.shape[1] < max(spec.demand_windows):
        msg = "history is shorter than the longest demand window"
        raise EngineError(msg)


class InventoryEngine:
    """Simulates N store-item pairs through one episode, one day per :meth:`step`.

    Args:
        inputs: Demand and calendar inputs of the episode.
        params: Lead time, demand noise and cost settings of the episode.
        settings: Fixed simulator settings.
        spec: Observation layout.
        rng: Source of every random draw (lateness, demand, record noise).
        allocate: Allocation hook (step 4); identity by default.
        smooth: Supplier smoothing hook, run after allocation; none by default.
        initial_on_hand: Starting on-hand per pair; default
            ``round(initial_cover_days * mu)``.
    """

    def __init__(
        self,
        inputs: EngineInputs,
        params: EpisodeParams,
        settings: EngineSettings,
        spec: FeatureSpec,
        rng: np.random.Generator,
        *,
        allocate: AllocationHook = identity_allocation,
        smooth: SmoothingHook | None = None,
        initial_on_hand: npt.ArrayLike | None = None,
    ) -> None:
        _check_setup(inputs, params, settings, spec)
        self.inputs = inputs
        self.params = params
        self.settings = settings
        self.spec = spec
        self.rng = rng
        self.allocate = allocate
        self.smooth = smooth
        self.rates: UnitCosts = unit_costs(
            inputs.unit_price,
            gross_margin=params.gross_margin,
            holding_rate=params.holding_rate,
            beta=params.beta,
            fixed_order_cost=settings.fixed_order_cost,
            days_per_year=settings.days_per_year,
        )
        self.builder = ObservationBuilder(
            spec, inputs.store_id, inputs.cat_id, inputs.dept_id, inputs.mu
        )
        _, self._supplier_code = np.unique(inputs.supplier_id, return_inverse=True)
        self._n_suppliers = int(np.max(self._supplier_code)) + 1 if inputs.n_pairs else 0
        dates = pd.DatetimeIndex(inputs.dates)
        self._weekday = np.asarray(dates.day_of_week, dtype=np.int64)
        self._month = np.asarray(dates.month, dtype=np.int64)
        n, t = inputs.n_pairs, inputs.n_days
        if initial_on_hand is None:
            start = np.floor(settings.initial_cover_days * inputs.mu + 0.5)
        else:
            start = np.broadcast_to(np.asarray(initial_on_hand), (n,))
        if np.any(np.asarray(start) < 0):
            msg = "initial on-hand must be non-negative"
            raise EngineError(msg)
        self.on_hand: IntArray = np.asarray(start, dtype=np.int64).copy()
        self.pipeline: IntArray = np.zeros((n, settings.n_slots), dtype=np.int64)
        self._pipe_orders = np.zeros((n, settings.n_slots), dtype=np.int64)
        self._pipe_late = np.zeros((n, settings.n_slots), dtype=np.int64)
        w = settings.on_time_window_days
        self._arrived_orders = np.zeros((n, w), dtype=np.int64)
        self._arrived_late = np.zeros((n, w), dtype=np.int64)
        h = inputs.history.shape[1]
        self._demand_buffer = np.zeros((n, h + t))
        self._demand_buffer[:, :h] = inputs.history
        self._history_len = h
        self.trace = Trace.empty(t, n)
        self.counters = Counters()
        self.day = 0
        self.last_fill_ratio = 1.0
        self.recorded_on_hand: IntArray = self.on_hand.copy()
        self._start_day()

    # --- daily cycle ------------------------------------------------------------

    @property
    def done(self) -> bool:
        """Whether every day of the episode has been simulated."""
        return self.day >= self.inputs.n_days

    def _start_day(self) -> None:
        """Step 1: today's arrivals join on-hand; then draw today's on-hand records."""
        arrivals = self.pipeline[:, 0].copy()
        arrived_orders = self._pipe_orders[:, 0].copy()
        arrived_late = self._pipe_late[:, 0].copy()
        for pipe in (self.pipeline, self._pipe_orders, self._pipe_late):
            pipe[:, :-1] = pipe[:, 1:]
            pipe[:, -1] = 0
        self.on_hand += arrivals
        self.trace.arrivals[self.day] = arrivals
        slot = self.day % self.settings.on_time_window_days
        self._arrived_orders[:, slot] = arrived_orders
        self._arrived_late[:, slot] = arrived_late
        self.recorded_on_hand = self._record(self.on_hand)

    def _record(self, on_hand: IntArray) -> IntArray:
        """On-hand as the store's records show it (equal to the truth without noise)."""
        s = self.settings
        if not s.noise_enabled or s.noise_probability == 0:
            exact: IntArray = on_hand.copy()
            return exact
        n = len(on_hand)
        wrong = self.rng.random(n) < s.noise_probability
        error = self.rng.uniform(-s.noise_max_relative_error, s.noise_max_relative_error, n)
        noisy = np.floor(on_hand * (1.0 + error) + 0.5).astype(np.int64)
        recorded: IntArray = np.where(wrong, np.maximum(noisy, 0), on_hand)
        return recorded

    def on_time_rate(self) -> FloatArray:
        """Recent share of on-time arrivals of each pair's supplier (prior if none yet)."""
        arrived = np.bincount(
            self._supplier_code,
            weights=self._arrived_orders.sum(axis=1),
            minlength=self._n_suppliers,
        )
        late = np.bincount(
            self._supplier_code,
            weights=self._arrived_late.sum(axis=1),
            minlength=self._n_suppliers,
        )
        prior = 1.0 - self.params.late_rate
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = np.where(arrived > 0, 1.0 - late / arrived, prior)
        per_pair: FloatArray = rate[self._supplier_code]
        return per_pair

    def observe(self) -> npt.NDArray[np.float32]:
        """Step 2: observation of every pair for today, shape (N, spec.size)."""
        if self.done:
            msg = "the episode is over; there is no observation"
            raise EngineError(msg)
        return self._build(self.day, self.recorded_on_hand)

    def final_observation(self) -> npt.NDArray[np.float32]:
        """Observation of the state the episode ends in, shape (N, spec.size).

        Stock and demand features are those after the last day; calendar inputs repeat
        the last simulated day, since the episode has no next day (ADR-022).

        Raises:
            EngineError: If the episode is not over.
        """
        if not self.done:
            msg = "the episode is still running; use observe()"
            raise EngineError(msg)
        return self._build(self.inputs.n_days, self._record(self.on_hand))

    def _build(self, t: int, recorded: IntArray) -> npt.NDArray[np.float32]:
        """Observation with demand history up to day ``t`` (exclusive)."""
        h = self._history_len
        window = max(self.spec.demand_windows)
        recent = self._demand_buffer[:, h + t - window : h + t]
        c = min(t, self.inputs.n_days - 1)
        return self.builder.build(
            DayInputs(
                on_hand=recorded,
                pipeline=self.pipeline,
                recent_demand=recent,
                weekday=int(self._weekday[c]),
                month=int(self._month[c]),
                events=self.inputs.events[c],
                snap=self.inputs.snap[:, c],
                price_change=self.inputs.price_change[:, c],
                lead_time_mean=self.params.lead_time_mean,
                lead_time_std=self.params.lead_time_std,
                on_time_rate=self.on_time_rate(),
                warehouse_fill_ratio=self.last_fill_ratio,
            )
        )

    def order_quantities(self, actions: npt.ArrayLike) -> IntArray:
        """Step 3: ``q = max(0, round(k * mu_hat - IP))``, rounding halves up.

        ``IP`` uses the recorded on-hand, as a real ordering system would.

        Raises:
            EngineError: If an action is not an integer in ``{0, ..., max_days_of_cover}``.
        """
        position = self.recorded_on_hand + self.pipeline.sum(axis=1)
        try:
            return days_of_cover_quantities(
                actions,
                self.inputs.forecast_mean[:, self.day],
                position,
                self.settings.max_days_of_cover,
            )
        except PolicyError as exc:
            raise EngineError(str(exc)) from exc

    def policy_context(self) -> PolicyContext:
        """What an ordering policy sees today (a ``PolicyContext``)."""
        t, last = self.day, self.inputs.n_days - 1
        days = np.minimum(np.arange(t, t + self.params.base_lead_days + 1), last)
        return PolicyContext(
            day=t,
            inventory_position=self.recorded_on_hand + self.pipeline.sum(axis=1),
            forecast_mean=self.inputs.forecast_mean[:, t],
            forecast_window=self.inputs.forecast_mean[:, days],
            dispersion_window=self.inputs.dispersion[:, days],
            mu=self.inputs.mu,
            holding=self.rates.holding,
            lost_sale=self.rates.lost_sale,
            fixed_order=self.rates.fixed_order,
            lead_time_days=self.params.base_lead_days,
            max_days_of_cover=self.settings.max_days_of_cover,
        )

    def lead_time_demand(self) -> FloatArray:
        """``D_hat^(L+1)``: forecast mean summed over today and the next ``L`` days.

        Past the last simulated day the last day's forecast is repeated (ADR-018).
        """
        t, last = self.day, self.inputs.n_days - 1
        days = np.minimum(np.arange(t, t + self.params.base_lead_days + 1), last)
        total: FloatArray = self.inputs.forecast_mean[:, days].sum(axis=1)
        return total

    def context(self) -> AllocationContext:
        """What the allocation and smoothing rules see today."""
        return AllocationContext(
            day=self.day,
            on_hand=self.on_hand.copy(),
            pipeline=self.pipeline.copy(),
            forecast_mean=self.inputs.forecast_mean[:, self.day],
            store_id=self.inputs.store_id,
            supplier_id=self.inputs.supplier_id,
            warehouse_fill_rate=self.params.warehouse_fill_rate,
            recorded_on_hand=self.recorded_on_hand.copy(),
            item_id=self.inputs.item_id,
            lead_time_demand=self.lead_time_demand(),
            max_days_of_cover=self.settings.max_days_of_cover,
        )

    def _ship(self, orders: IntArray) -> tuple[IntArray, IntArray]:
        """Step 4: the allocation hook, then the smoothing hook, both checked.

        Returns:
            Allocated and shipped units per pair.
        """
        context = self.context()
        allocated = np.asarray(self.allocate(orders.copy(), context))
        if allocated.shape != orders.shape or np.any(allocated < 0) or np.any(allocated > orders):
            msg = "allocation must return 0 <= shipped <= requested for every pair"
            raise EngineError(msg)
        allocated = allocated.astype(np.int64)
        if self.smooth is None:
            return allocated, allocated.copy()
        shipped = np.asarray(self.smooth(allocated.copy(), orders.copy(), context))
        ceiling = np.maximum(allocated, context.cover_limit)
        if shipped.shape != orders.shape or np.any(shipped < 0) or np.any(shipped > ceiling):
            msg = "smoothing must return 0 <= shipped <= max(allocated, cover limit) for every pair"
            raise EngineError(msg)
        return allocated, shipped.astype(np.int64)

    def _dispatch(self, shipped: IntArray) -> None:
        """Put shipped orders in the pipeline with their lead times."""
        p = self.params
        n = len(shipped)
        if self.inputs.fixed_delay is not None:
            extra = self.inputs.fixed_delay[:, self.day].astype(np.int64)
            late = extra > 0
        else:
            late = self.rng.random(n) < p.late_rate
            delay = self.rng.integers(p.late_delay_min_days, p.late_delay_max_days + 1, n)
            extra = np.where(late, delay, 0)
        lead = p.base_lead_days + extra
        placed = shipped > 0
        rows = np.flatnonzero(placed)
        slots = lead[placed] - 1
        np.add.at(self.pipeline, (rows, slots), shipped[placed])
        np.add.at(self._pipe_orders, (rows, slots), 1)
        np.add.at(self._pipe_late, (rows, slots), late[placed].astype(np.int64))
        self.counters.orders_placed += int(placed.sum())
        self.counters.orders_late += int((late & placed).sum())

    def _demand(self) -> IntArray:
        """Step 5a: today's demand."""
        t = self.day
        if self.inputs.fixed_demand is not None:
            fixed: IntArray = self.inputs.fixed_demand[:, t].astype(np.int64)
            return fixed
        mean = self.inputs.forecast_mean[:, t] * self.inputs.demand_multiplier[t]
        alpha = self.inputs.dispersion[:, t] * self.params.demand_noise
        return sample_demand(mean, alpha, self.rng)

    def step(self, actions: npt.ArrayLike) -> StepResult:
        """Run steps 3 to 6 of today, then step 1 of tomorrow.

        Args:
            actions: Days-of-cover target ``k`` per pair, integers in ``0..21``.

        Raises:
            EngineError: If the episode is over or the actions are invalid.
        """
        if self.done:
            msg = "the episode is over; call reset or build a new engine"
            raise EngineError(msg)
        return self._run_day(self.order_quantities(actions))

    def step_quantities(self, quantities: npt.ArrayLike) -> StepResult:
        """Like :meth:`step`, with requested units per pair instead of days of cover.

        The requests pass through the same allocation and smoothing rules.

        Raises:
            EngineError: If the episode is over or a quantity is not a non-negative integer.
        """
        if self.done:
            msg = "the episode is over; call reset or build a new engine"
            raise EngineError(msg)
        q = np.asarray(quantities)
        n = self.inputs.n_pairs
        if q.shape != (n,) or not np.issubdtype(q.dtype, np.integer) or np.any(q < 0):
            msg = f"quantities must be {n} non-negative integers, got shape {q.shape}"
            raise EngineError(msg)
        return self._run_day(q.astype(np.int64))

    def _run_day(self, orders: IntArray) -> StepResult:
        """Steps 4 to 6 for today's requests, then step 1 of tomorrow."""
        t = self.day
        allocated, shipped = self._ship(orders)
        self._dispatch(shipped)
        demand = self._demand()
        sales = np.minimum(demand, self.on_hand)
        lost = demand - sales
        on_hand_end = self.on_hand - sales
        # An order is placed when the store requests units or smoothing ships some (ADR-021).
        cost = daily_cost(on_hand_end, lost, np.maximum(orders, shipped), self.rates)

        tr = self.trace
        tr.demand[t], tr.sales[t], tr.lost[t] = demand, sales, lost
        tr.on_hand[t], tr.orders[t], tr.shipped[t] = on_hand_end, orders, shipped
        tr.allocated[t] = allocated
        tr.holding_cost[t] = cost.holding
        tr.lost_sales_cost[t] = cost.lost_sales
        tr.ordering_cost[t] = cost.ordering
        self._demand_buffer[:, self._history_len + t] = demand
        requested = int(orders.sum())
        self.last_fill_ratio = float(allocated.sum()) / requested if requested else 1.0
        self.counters.shortfall_units += max(requested - int(shipped.sum()), 0)

        self.on_hand = on_hand_end
        self.day += 1
        if not self.done:
            self._start_day()
        return StepResult(
            cost=cost,
            demand=demand,
            sales=sales,
            lost=lost,
            orders=orders,
            allocated=allocated,
            shipped=shipped,
            done=self.done,
        )

    # --- service metrics --------------------------------------------------------

    def fill_rate(self) -> float:
        """Total sales / total demand over the days simulated so far (1 if no demand)."""
        days = slice(0, self.day)
        demand = int(self.trace.demand[days].sum())
        return float(self.trace.sales[days].sum()) / demand if demand else 1.0

    def fill_rate_by_pair(self) -> FloatArray:
        """Fill rate of each pair so far (1 where a pair had no demand)."""
        days = slice(0, self.day)
        demand = self.trace.demand[days].sum(axis=0).astype(np.float64)
        sales = self.trace.sales[days].sum(axis=0).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            rate: FloatArray = np.where(demand > 0, sales / demand, 1.0)
        return rate

    def fill_rate_by_store(self) -> dict[str, float]:
        """Fill rate of each store so far, the plan's per-store service metric."""
        days = slice(0, self.day)
        frame = (
            pd.DataFrame(
                {
                    "store": self.inputs.store_id,
                    "demand": self.trace.demand[days].sum(axis=0),
                    "sales": self.trace.sales[days].sum(axis=0),
                }
            )
            .groupby("store")[["demand", "sales"]]
            .sum()
        )
        return {
            str(store): float(row.sales) / float(row.demand) if row.demand else 1.0
            for store, row in frame.iterrows()
        }
