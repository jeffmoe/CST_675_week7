"""Holdout runs of every policy with common random numbers (plan Sections 4.3 and 7).

For each scenario (base case, floors, stress) and replication ``r`` the runner draws one
demand path, one set of lead-time delays and, in shock scenarios, one shock, from
``SeedSequence([seed, r])``. Every policy then runs on those same draws, so the
difference between two policies in replication ``r`` comes from the policies alone, and
comparisons are paired. Demand does not depend on the policy under lost sales, so fixing
it is exact, not an approximation.

Policies:

* the tuned baselines of plan 3.4 (``base_stock``, ``ss``, ``capped_base_stock``) and
  the ``newsvendor``;
* ``ppo``: the trained network, deterministic;
* ``ppo_guarded``: the same network behind the shock detector and tuned base-stock
  fallback of plan 4.5 (:mod:`rl_inventory.evaluation.shock`);
* ``hybrid``: per segment, ``ppo`` where it passes Gate B and the segment's best
  baseline elsewhere (plan 3.5).

Each run becomes a flat metrics dict (:func:`rl_inventory.evaluation.metrics.run_metrics`);
:func:`aggregate` turns replications into means, confidence intervals and paired
differences against the best baseline.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from rl_inventory.config import Config
from rl_inventory.demand.forecast import sample_demand
from rl_inventory.env.engine import EngineInputs
from rl_inventory.env.panel import PairPanel
from rl_inventory.env.scenario import EpisodeParams, base_params, draw_shock, history_days
from rl_inventory.env.scenario import Scenario as Episode
from rl_inventory.evaluation.metrics import (
    Interval,
    Trajectory,
    cost_saving_pct,
    paired_differences,
    run_metrics,
    summarize,
)
from rl_inventory.evaluation.shock import GuardedPolicy, ShockDetector
from rl_inventory.evaluation.stress import Scenario
from rl_inventory.policies.base import (
    IntArray,
    ObsArray,
    Policy,
    PolicyContext,
    days_of_cover_quantities,
)
from rl_inventory.policies.simulate import Run, build_run

logger = logging.getLogger(__name__)

StrArray = npt.NDArray[np.str_]
PPO = "ppo"
GUARDED = "ppo_guarded"
HYBRID = "hybrid"
LEARNED = (PPO, GUARDED)


class EvaluationError(ValueError):
    """Raised when the evaluation cannot run (no model, no holdout, untuned baselines)."""


# --- policies ---------------------------------------------------------------------------


class Predictor(Protocol):
    """Anything with SB3's ``predict``."""

    def predict(  # noqa: D102
        self,
        observation: Any,
        state: Any = ...,
        episode_start: Any = ...,
        deterministic: bool = ...,
    ) -> tuple[Any, Any]: ...


class Normalizer(Protocol):
    """Anything with VecNormalize's ``normalize_obs``."""

    def normalize_obs(self, obs: Any) -> Any:  # noqa: D102
        ...


class ModelPolicy:
    """A trained network as a :class:`~rl_inventory.policies.base.Policy`.

    Picks ``k`` deterministically from the normalized observation and orders
    ``max(0, round(k * mu_hat - IP))``, as in training.

    Args:
        model: The SB3 model.
        normalizer: Training observation statistics, or None if training used none.
    """

    def __init__(self, model: Predictor, normalizer: Normalizer | None) -> None:
        self.model = model
        self.normalizer = normalizer
        self.uses_observation = True
        self.last_actions: IntArray | None = None

    def predict_k(self, observation: npt.ArrayLike) -> IntArray:
        """Days-of-cover target per row of ``observation``."""
        x = np.nan_to_num(np.asarray(observation, dtype=np.float32))
        if self.normalizer is not None:
            x = np.asarray(self.normalizer.normalize_obs(x), dtype=np.float32)
        actions, _ = self.model.predict(x, deterministic=True)
        out: IntArray = np.asarray(actions, dtype=np.int64).reshape(-1)
        return out

    def act(self, observation: ObsArray | None, context: PolicyContext) -> IntArray:
        """Requested units for today."""
        if observation is None:
            msg = "the model policy needs observations"
            raise EvaluationError(msg)
        k = np.clip(self.predict_k(observation), 0, context.max_days_of_cover)
        self.last_actions = k
        return days_of_cover_quantities(
            k,
            np.nan_to_num(context.forecast_mean),
            context.inventory_position,
            context.max_days_of_cover,
        )


class HybridPolicy:
    """Each pair ordered by the policy chosen for its segment (plan 3.5).

    Args:
        members: Policies by name.
        choice: Name of the policy of each pair, shape (N,).
    """

    def __init__(self, members: Mapping[str, Policy], choice: npt.ArrayLike) -> None:
        self.choice: StrArray = np.asarray(choice).astype(str)
        unknown = sorted(set(self.choice.tolist()) - set(members))
        if unknown:
            msg = f"hybrid choice names unknown policies {unknown}"
            raise EvaluationError(msg)
        self.members = {n: p for n, p in members.items() if n in set(self.choice.tolist())}
        self.uses_observation = any(p.uses_observation for p in self.members.values())

    def act(self, observation: ObsArray | None, context: PolicyContext) -> IntArray:
        """Requested units for today."""
        out = np.zeros(len(self.choice), dtype=np.int64)
        for name, policy in self.members.items():
            mask = self.choice == name
            obs = observation if policy.uses_observation else None
            out[mask] = np.asarray(policy.act(obs, context))[mask]
        return out


PolicyFactory = Callable[[Run], Policy]
"""Builds a policy for one run; stateful policies (the guard) need a fresh one per run."""


def fixed(policy: Policy) -> PolicyFactory:
    """Factory of a stateless policy."""
    return lambda _run: policy


def guarded(primary: PolicyFactory, fallback: Policy, config: Config) -> PolicyFactory:
    """Factory of ``primary`` behind a shock detector wired to the run's smoother."""

    def make(run: Run) -> Policy:
        inputs, smoother = run.engine.inputs, run.smoother

        def lift(suppliers: set[str]) -> None:
            if smoother is not None:
                smoother.cap_lifted.update(suppliers)

        def restore(suppliers: set[str]) -> None:
            if smoother is not None:
                smoother.cap_lifted.difference_update(suppliers)

        detector = ShockDetector(
            config.evaluation.shock_detection,
            inputs.store_id,
            inputs.item_id,
            inputs.supplier_id,
            on_lift=lift,
            on_restore=restore,
        )
        return GuardedPolicy(primary(run), fallback, detector)

    return make


def hybrid(members: Mapping[str, PolicyFactory], choice: npt.ArrayLike) -> PolicyFactory:
    """Factory of a :class:`HybridPolicy` over fresh members."""
    names = set(np.asarray(choice).astype(str).tolist())

    def make(run: Run) -> Policy:
        return HybridPolicy({n: members[n](run) for n in names}, choice)

    return make


# --- replications -----------------------------------------------------------------------


def holdout_window(panel: PairPanel, config: Config) -> tuple[int, int]:
    """Panel column of the first holdout day and the number of holdout days.

    Raises:
        EvaluationError: If the holdout does not fit the panel or lacks forecasts.
    """
    split = config.data.split
    start = panel.offset(split.holdout_start)
    end = min(panel.offset(split.holdout_end), panel.n_days - 1)
    length = end - start + 1
    if start - history_days(config) < 0 or length < 1:
        msg = f"the holdout from {split.holdout_start} does not fit the demand paths"
        raise EvaluationError(msg)
    gaps = np.isnan(panel.forecast_mean[:, start : end + 1]).any(axis=1)
    if gaps.any():
        msg = f"{int(gaps.sum())} pair(s) have no forecast on some holdout day"
        raise EvaluationError(msg)
    return start, length


@dataclasses.dataclass(frozen=True)
class Replication:
    """Everything random about one replication, shared by every policy.

    Attributes:
        index: Replication number.
        inputs: Engine inputs with fixed demand and fixed lead-time delays.
        params: Episode settings of the scenario.
        noise_seed: Seed of the engine's own stream (record noise only).
        shock_kind: ``jump``, ``drop`` or None.
    """

    index: int
    inputs: EngineInputs
    params: EpisodeParams
    noise_seed: np.random.SeedSequence
    shock_kind: str | None


def draw_replication(
    panel: PairPanel,
    config: Config,
    window: tuple[int, int],
    index: int,
    *,
    seed: int,
    shocks: bool,
) -> Replication:
    """Common random numbers of replication ``index`` for a scenario's ``config``.

    Separate child streams for the shock, demand and delays keep the draws aligned
    across scenarios: the demand stream of replication ``r`` is the same whether or
    not the scenario injects a shock.
    """
    shock_ss, demand_ss, delay_ss, noise_ss = np.random.SeedSequence([seed, index]).spawn(4)
    start, length = window
    params = base_params(config)
    shock = (
        draw_shock(config.env.shocks, length, np.random.default_rng(shock_ss)) if shocks else None
    )
    episode = Episode(start=start, length=length, params=params, shock=shock)
    inputs = EngineInputs.from_panel(panel, episode, history_days(config))
    mean = inputs.forecast_mean * inputs.demand_multiplier[None, :]
    demand = sample_demand(
        mean, inputs.dispersion * params.demand_noise, np.random.default_rng(demand_ss)
    )
    rng = np.random.default_rng(delay_ss)
    shape = (inputs.n_pairs, inputs.n_days)
    late = rng.random(shape) < params.late_rate
    extra = rng.integers(params.late_delay_min_days, params.late_delay_max_days + 1, shape)
    delay = np.where(late, extra, 0).astype(np.int64)
    fixed_inputs = dataclasses.replace(
        inputs, fixed_demand=demand.astype(np.int64), fixed_delay=delay
    )
    return Replication(index, fixed_inputs, params, noise_ss, None if shock is None else shock.kind)


@dataclasses.dataclass
class StateSample:
    """Observations sampled from a run, for permutation importance."""

    rows: list[ObsArray] = dataclasses.field(default_factory=list)
    per_day: int = 0
    rng: np.random.Generator = dataclasses.field(default_factory=lambda: np.random.default_rng(0))

    def add(self, observation: ObsArray) -> None:
        """Keep ``per_day`` random rows of today's observation."""
        n = observation.shape[0]
        take = min(self.per_day, n)
        if take > 0:
            idx = self.rng.choice(n, size=take, replace=False)
            self.rows.append(observation[idx].copy())

    def states(self) -> ObsArray:
        """All kept rows, shape (n, features)."""
        if not self.rows:
            return np.empty((0, 0), dtype=np.float32)
        out: ObsArray = np.concatenate(self.rows).astype(np.float32)
        return out


@dataclasses.dataclass(frozen=True)
class RunOutput:
    """One policy's run of one replication."""

    trajectory: Trajectory
    metrics: dict[str, float]


def simulate(
    factory: PolicyFactory,
    replication: Replication,
    config: Config,
    segment: npt.ArrayLike,
    *,
    states: StateSample | None = None,
) -> RunOutput:
    """Run one policy through one replication and summarise it."""
    rng = np.random.default_rng(replication.noise_seed)
    run = build_run(replication.inputs, replication.params, config, rng)
    policy = factory(run)
    engine = run.engine
    n, t = engine.inputs.n_pairs, engine.inputs.n_days
    actions = np.zeros((t, n), dtype=np.int64)
    fallback = np.zeros((t, n), dtype=bool)
    has_actions = False
    while not engine.done:
        day = engine.day
        obs = engine.observe() if policy.uses_observation else None
        if states is not None and obs is not None:
            states.add(obs)
        quantities = policy.act(obs, engine.policy_context())
        result = engine.step_quantities(np.asarray(quantities, dtype=np.int64))
        chosen = getattr(policy, "last_actions", None)
        if chosen is not None:
            actions[day] = chosen
            has_actions = True
        if isinstance(policy, GuardedPolicy):
            fallback[day] = policy.last_fallback
            policy.observe_demand(result.demand)
    tr = engine.trace
    inputs = engine.inputs
    trajectory = Trajectory(
        demand=tr.demand,
        sales=tr.sales,
        on_hand=tr.on_hand,
        orders=tr.orders,
        shipped=tr.shipped,
        holding_cost=tr.holding_cost,
        lost_sales_cost=tr.lost_sales_cost,
        ordering_cost=tr.ordering_cost,
        snap=inputs.snap.T > 0,
        store_id=inputs.store_id,
        cat_id=inputs.cat_id,
        segment=np.asarray(segment).astype(str),
        mu=inputs.mu,
        unit_price=inputs.unit_price,
        floor_breaches=0 if run.smoother is None else len(run.smoother.events),
        floor_shortfall_events=len(run.allocator.events),
        max_days_of_cover=config.env.max_days_of_cover,
        actions=actions if has_actions else None,
        fallback=fallback if isinstance(policy, GuardedPolicy) else None,
    )
    metrics = run_metrics(trajectory)
    if isinstance(policy, GuardedPolicy):
        metrics["fallback_switches"] = float(
            sum(1 for e in policy.detector.events if e.to_fallback)
        )
    return RunOutput(trajectory, metrics)


Runs = dict[str, list[dict[str, float]]]
"""Per policy, one metrics dict per replication."""


def run_scenario(
    scenario: Scenario,
    config: Config,
    panel: PairPanel,
    segment: npt.ArrayLike,
    policies: Mapping[str, PolicyFactory],
    *,
    replications: int,
    seed: int,
    sample: tuple[str, StateSample] | None = None,
) -> Runs:
    """Every policy on every replication of ``scenario`` (``config`` already applied).

    Args:
        scenario: The setting (its ``shocks`` flag decides shock injection).
        config: The scenario's config.
        panel: Demand inputs.
        segment: Velocity segment of each pair.
        policies: Factories by name.
        replications: Number of replications ``R``.
        seed: Seed of the common random numbers.
        sample: Policy name whose first-replication states are sampled.
    """
    window = holdout_window(panel, config)
    out: Runs = {name: [] for name in policies}
    for r in range(replications):
        rep = draw_replication(panel, config, window, r, seed=seed, shocks=scenario.shocks)
        for name, factory in policies.items():
            states = sample[1] if sample is not None and sample[0] == name and r == 0 else None
            result = simulate(factory, rep, config, segment, states=states)
            result.metrics["replication"] = float(r)
            out[name].append(result.metrics)
        logger.info("%s: replication %d of %d done", scenario.name, r + 1, replications)
    return out


# --- aggregation ------------------------------------------------------------------------


def best_policy(
    summaries: Mapping[str, Mapping[str, Interval]], candidates: Sequence[str], metric: str
) -> str:
    """The candidate with the lowest mean ``metric`` (ties go to the first listed)."""
    present = [c for c in candidates if c in summaries and metric in summaries[c]]
    if not present:
        msg = f"no candidate among {list(candidates)} has {metric!r}"
        raise EvaluationError(msg)
    return min(present, key=lambda c: summaries[c][metric].mean)


@dataclasses.dataclass(frozen=True)
class ScenarioSummary:
    """Aggregated results of one scenario.

    Attributes:
        scenario: The setting.
        summaries: Per policy, the interval of every metric.
        best_baseline: Baseline with the lowest mean total cost.
        paired: Per policy, the interval of ``policy - best_baseline`` per metric.
        saving_pct: Per policy, total-cost saving against the best baseline in percent.
    """

    scenario: Scenario
    summaries: dict[str, dict[str, Interval]]
    best_baseline: str
    paired: dict[str, dict[str, Interval]]
    saving_pct: dict[str, float]

    def mean(self, policy: str, metric: str) -> float:
        """Mean of ``metric`` for ``policy`` (NaN if absent)."""
        interval = self.summaries.get(policy, {}).get(metric)
        return math.nan if interval is None else interval.mean


def aggregate(
    scenario: Scenario, runs: Runs, baselines: Sequence[str], level: float
) -> ScenarioSummary:
    """Means, intervals and paired differences of one scenario's runs."""
    summaries = {p: summarize(r, level) for p, r in runs.items() if r}
    best = best_policy(summaries, baselines, "total_cost")
    paired = {p: paired_differences(r, runs[best], level) for p, r in runs.items() if r}
    best_cost = summaries[best]["total_cost"].mean
    saving = {p: cost_saving_pct(s["total_cost"].mean, best_cost) for p, s in summaries.items()}
    return ScenarioSummary(scenario, summaries, best, paired, saving)


def segment_table(
    summary: ScenarioSummary, segments: Sequence[str]
) -> dict[str, dict[str, dict[str, float]]]:
    """``{policy: {segment: {"cost": mean, "fill_rate": mean}}}`` for Gate B."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for policy in summary.summaries:
        out[policy] = {
            seg: {
                "cost": summary.mean(policy, f"segment.{seg}.total_cost"),
                "fill_rate": summary.mean(policy, f"segment.{seg}.fill_rate"),
            }
            for seg in segments
        }
    return out


def pair_segments(cat_id: npt.ArrayLike, segment: npt.ArrayLike) -> StrArray:
    """``<category>/<velocity>`` per pair."""
    keys: StrArray = np.char.add(
        np.char.add(np.asarray(cat_id).astype(str), "/"), np.asarray(segment).astype(str)
    )
    return keys
