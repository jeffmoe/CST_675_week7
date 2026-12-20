"""Vectorised environment for one shared policy over many coupled store-items (plan 3.3, 4.2).

:class:`SharedPolicyVecEnv` implements Stable-Baselines3's ``VecEnv``. Each slot is one
store-item pair in one *world*; ``num_envs = n_worlds * n_items * n_stores``. A world is
one simulated calendar with its own start date and domain-randomised scenario. Slots in
a world share the warehouse (allocation) and supplier (smoothing) rules, so one store's
order can change what another receives. Every slot runs the same policy.

Each :meth:`~SharedPolicyVecEnv.step_wait` runs one engine day per world:
orders, then allocation, smoothing, demand and costs. Every slot of a world ends after
``episode_length`` days together; its info then carries ``terminal_observation``,
``TimeLimit.truncated`` and, on the world's first slot, ``world_metrics``. The world is
reset at once with a new start date and scenario.

Slots are ordered world first, then item, then store:
``slot = world * n_pairs + item * n_stores + store``.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import (
    VecEnv,
    VecEnvIndices,
    VecEnvObs,
    VecEnvStepReturn,
)

from rl_inventory.config import Config
from rl_inventory.env.allocation import WarehouseAllocator
from rl_inventory.env.engine import DemandSource, EngineInputs, EngineSettings, InventoryEngine
from rl_inventory.env.metrics import world_metrics
from rl_inventory.env.observation import FeatureSpec, build_feature_spec
from rl_inventory.env.panel import PairPanel
from rl_inventory.env.scenario import Scenario, draw_scenario, history_days
from rl_inventory.env.shaping import shaping_cost
from rl_inventory.env.smoothing import SupplierSmoother

logger = logging.getLogger(__name__)

ObsArray = npt.NDArray[np.float32]


def grid_order(panel: PairPanel) -> tuple[npt.NDArray[np.int64], int, int]:
    """Pair order sorted by item then store, and the numbers of items and stores.

    Raises:
        ValueError: If the panel is not a complete item x store grid.
    """
    items, stores = np.unique(panel.item_id), np.unique(panel.store_id)
    keys = list(zip(panel.item_id.tolist(), panel.store_id.tolist(), strict=True))
    if len(set(keys)) != len(keys) or len(keys) != len(items) * len(stores):
        msg = (
            f"the panel must hold every item at every store exactly once; got {len(keys)} "
            f"pairs for {len(items)} items and {len(stores)} stores"
        )
        raise ValueError(msg)
    order = np.lexsort((panel.store_id, panel.item_id)).astype(np.int64)
    return order, len(items), len(stores)


class World:
    """One simulated calendar: an engine and the fixed rules its pairs share.

    Args:
        panel: The world's pairs (an item x store grid).
        config: Simulator, rule and scenario settings.
        rng: Source of every draw of this world (scenarios and simulation).
        randomize, shocks, demand_source, start, episode_length, items_per_world: As in
            :class:`SharedPolicyVecEnv`.

    Attributes:
        panel: Pairs of the running episode (all of ``full_panel`` unless
            ``items_per_world`` is set).
        cap_lifted: Suppliers whose smoothing band is lifted; kept across episodes.
        episodes: Episodes started so far.
    """

    render_mode: str | None = None

    def __init__(
        self,
        panel: PairPanel,
        config: Config,
        rng: np.random.Generator,
        *,
        settings: EngineSettings,
        spec: FeatureSpec,
        randomize: bool | None,
        shocks: bool,
        demand_source: DemandSource,
        start: int | None,
        episode_length: int | None,
        items_per_world: int | None = None,
    ) -> None:
        self.full_panel = panel
        self.panel = panel
        self.items_per_world = items_per_world
        self.config = config
        self.rng = rng
        self.settings = settings
        self.spec = spec
        self.randomize = randomize
        self.shocks = shocks
        self.demand_source: DemandSource = demand_source
        self.start = start
        self.episode_length = episode_length
        self.cap_lifted: set[str] = set()
        self.episodes = 0
        self.scenario: Scenario | None = None
        self._engine: InventoryEngine | None = None
        self.allocator = WarehouseAllocator(config.env.floor)
        self.smoother: SupplierSmoother | None = None
        self.scale = np.ones(panel.n_pairs)

    @property
    def engine(self) -> InventoryEngine:
        """The running episode's engine."""
        if self._engine is None:
            msg = "the world has no episode yet; call reset()"
            raise RuntimeError(msg)
        return self._engine

    def new_episode(self) -> ObsArray:
        """Draw items and a scenario, build the rules and engine; returns the first observation."""
        if self.items_per_world is not None:
            items = np.unique(self.full_panel.item_id)
            chosen = self.rng.choice(items, size=self.items_per_world, replace=False)
            self.panel = self.full_panel.select(np.isin(self.full_panel.item_id, chosen))
        self.scenario = draw_scenario(
            self.panel,
            self.config,
            self.rng,
            randomize=self.randomize,
            shocks=self.shocks,
            start=self.start,
            length=self.episode_length,
        )
        inputs = EngineInputs.from_panel(
            self.panel, self.scenario, history_days(self.config), self.demand_source
        )
        self.allocator = WarehouseAllocator(self.config.env.floor)
        self.smoother = SupplierSmoother.from_config(self.config, self.cap_lifted)
        self._engine = InventoryEngine(
            inputs,
            self.scenario.params,
            self.settings,
            self.spec,
            self.rng,
            allocate=self.allocator,
            smooth=self.smoother,
        )
        self.scale = inputs.mu * inputs.unit_price
        self.episodes += 1
        return self._engine.observe()

    def episode_info(self) -> dict[str, Any]:
        """Start date, shock and drawn settings of the running episode."""
        scenario = self.scenario
        if scenario is None:
            return {}
        return {
            "start_date": str(self.engine.inputs.dates[0]),
            "shock": None if scenario.shock is None else scenario.shock.kind,
            "warehouse_fill_rate": scenario.params.warehouse_fill_rate,
        }

    def metrics(self) -> dict[str, Any]:
        """:func:`~rl_inventory.env.metrics.world_metrics` of the running episode."""
        return {**world_metrics(self.engine, self.allocator, self.smoother), **self.episode_info()}

    def lift_cap(self, suppliers: Iterable[str]) -> None:
        """Lift the smoothing band for ``suppliers`` (a detected shock or a planner)."""
        self.cap_lifted.update(suppliers)
        if self.smoother is not None:
            self.smoother.cap_lifted.update(suppliers)

    def restore_cap(self, suppliers: Iterable[str] | None = None) -> None:
        """Re-apply the band for ``suppliers`` (all when None)."""
        names = set(self.cap_lifted) if suppliers is None else set(suppliers)
        self.cap_lifted -= names
        if self.smoother is not None:
            self.smoother.cap_lifted -= names


class SharedPolicyVecEnv(VecEnv):
    """SB3 ``VecEnv`` over ``n_worlds`` coupled worlds of an item x store grid.

    Args:
        panel: Demand inputs; must hold every item at every store exactly once.
        config: Simulator, rule, cost and scenario settings.
        n_worlds: Number of independent calendars.
        seed: Seed of the worlds' random streams (default ``config.seed``).
        randomize: Domain randomization (default ``env.randomization.enabled``).
        shocks: Whether shocks may be injected.
        demand_source: ``model`` samples demand; ``replay`` replays history.
        start: Fixed start column for every world (evaluation); drawn when None.
        episode_length: Days per episode (default ``env.episode_length``).
        items_per_world: If set, each world simulates this many items (at every store),
            drawn afresh at each of its episodes; all items when None.

    The reward of a slot is its day's cost divided by ``mu * price`` and negated, as in
    :class:`~rl_inventory.env.single_env.SingleStoreItemEnv` (ADR-008), plus the optional
    ``reward`` shaping terms of :mod:`rl_inventory.env.shaping` (ADR-044, off by default).
    """

    def __init__(
        self,
        panel: PairPanel,
        config: Config,
        n_worlds: int,
        *,
        seed: int | None = None,
        randomize: bool | None = None,
        shocks: bool = True,
        demand_source: DemandSource = "model",
        start: int | None = None,
        episode_length: int | None = None,
        items_per_world: int | None = None,
    ) -> None:
        if n_worlds < 1:
            msg = "n_worlds must be at least 1"
            raise ValueError(msg)
        order, n_items, self.n_stores = grid_order(panel)
        if items_per_world is not None and not 1 <= items_per_world <= n_items:
            msg = f"items_per_world must lie in 1..{n_items}"
            raise ValueError(msg)
        self.n_items = n_items if items_per_world is None else items_per_world
        self.panel = panel.select(order)
        self.config = config
        self.n_worlds = n_worlds
        self.n_pairs = self.n_items * self.n_stores
        self.feature_spec: FeatureSpec = build_feature_spec(config)
        settings = EngineSettings.from_config(config)
        self.worlds = [
            World(
                self.panel,
                config,
                np.random.default_rng(0),
                settings=settings,
                spec=self.feature_spec,
                randomize=randomize,
                shocks=shocks,
                demand_source=demand_source,
                start=start,
                episode_length=episode_length,
                items_per_world=None if items_per_world == n_items else items_per_world,
            )
            for _ in range(n_worlds)
        ]
        self._seed = config.seed if seed is None else seed
        self._pending_seed: int | None = self._seed
        self._actions: npt.NDArray[np.int64] | None = None
        super().__init__(
            n_worlds * self.n_pairs,
            spaces.Box(low=self.feature_spec.low, high=self.feature_spec.high, dtype=np.float32),
            spaces.Discrete(config.env.n_actions),
        )

    # --- layout ------------------------------------------------------------------

    @property
    def item_ids(self) -> npt.NDArray[np.str_]:
        """Item of each slot of world 0's running episode, shape (n_pairs,)."""
        return self.worlds[0].panel.item_id

    @property
    def store_ids(self) -> npt.NDArray[np.str_]:
        """Store of each slot of a world, shape (n_pairs,) (the same in every world)."""
        return self.worlds[0].panel.store_id

    def slot(self, world: int, item: int, store: int) -> int:
        """Slot index of item ``item`` at store ``store`` in world ``world``."""
        return world * self.n_pairs + item * self.n_stores + store

    def _world_slice(self, w: int) -> slice:
        return slice(w * self.n_pairs, (w + 1) * self.n_pairs)

    # --- VecEnv API --------------------------------------------------------------

    def seed(self, seed: int | None = None) -> Sequence[int | None]:
        """Reseed every world at the next :meth:`reset`; returns the seed per slot.

        The worlds' streams are spawned from one ``numpy.random.SeedSequence(seed)``.
        """
        if seed is None:
            seed = int(np.random.SeedSequence().entropy % (2**32))  # type: ignore[operator]
        self._pending_seed = seed
        return [seed] * self.num_envs

    def reset(self) -> VecEnvObs:
        """Start a new episode in every world; returns the stacked observations."""
        if self._pending_seed is not None:
            self._seed = self._pending_seed
            children = np.random.SeedSequence(self._seed).spawn(self.n_worlds)
            for world, child in zip(self.worlds, children, strict=True):
                world.rng = np.random.default_rng(child)
            self._pending_seed = None
        obs = np.empty((self.num_envs, self.feature_spec.size), dtype=np.float32)
        for w, world in enumerate(self.worlds):
            obs[self._world_slice(w)] = world.new_episode()
            info = {"world": w, **world.episode_info()}
            self.reset_infos[w * self.n_pairs : (w + 1) * self.n_pairs] = [
                dict(info) for _ in range(self.n_pairs)
            ]
        self._reset_seeds()
        self._options = [{} for _ in range(self.num_envs)]
        return obs

    def step_async(self, actions: np.ndarray) -> None:
        """Store one action per slot: a days-of-cover target ``k`` in 0..21.

        Raises:
            ValueError: If there is not one integer action per slot.
        """
        a = np.asarray(actions)
        if a.size != self.num_envs or not np.issubdtype(a.dtype, np.integer):
            msg = f"need {self.num_envs} integer actions, got shape {a.shape} and dtype {a.dtype}"
            raise ValueError(msg)
        self._actions = a.reshape(self.num_envs).astype(np.int64)

    def step_wait(self) -> VecEnvStepReturn:
        """Simulate one day in every world; auto-reset worlds whose episode ended."""
        if self._actions is None:
            msg = "call step_async() before step_wait()"
            raise RuntimeError(msg)
        actions, self._actions = self._actions, None
        obs = np.empty((self.num_envs, self.feature_spec.size), dtype=np.float32)
        rewards = np.empty(self.num_envs, dtype=np.float32)
        dones = np.zeros(self.num_envs, dtype=bool)
        infos: list[dict[str, Any]] = []
        for w, world in enumerate(self.worlds):
            rows = self._world_slice(w)
            engine = world.engine
            result = engine.step(actions[rows])
            extra = shaping_cost(
                self.config.reward,
                floor=self.config.env.floor,
                demand=result.demand,
                sales=result.sales,
                on_hand=engine.trace.on_hand[engine.day - 1],
                mu=engine.inputs.mu,
                unit_price=engine.inputs.unit_price,
            )
            rewards[rows] = -(result.cost.total + extra) / world.scale
            if not result.done:
                obs[rows] = world.engine.observe()
                infos.extend({"world": w} for _ in range(self.n_pairs))
                continue
            terminal = world.engine.final_observation()
            metrics = world.metrics()
            logger.info(
                "world %d episode %d done: cost %.1f, worst-store fill rate %.3f",
                w,
                world.episodes,
                metrics["total_cost"],
                metrics["worst_store_fill_rate"],
            )
            obs[rows] = world.new_episode()
            dones[rows] = True
            ended = [
                {"world": w, "terminal_observation": terminal[j], "TimeLimit.truncated": True}
                for j in range(self.n_pairs)
            ]
            ended[0]["world_metrics"] = metrics
            infos.extend(ended)
        return obs, rewards, dones, infos

    def close(self) -> None:
        """Nothing to release: the worlds run in this process."""

    def _worlds_of(self, indices: VecEnvIndices) -> list[int]:
        return [i // self.n_pairs for i in self._get_indices(indices)]

    def get_attr(self, attr_name: str, indices: VecEnvIndices = None) -> list[Any]:
        """Attribute of the world of each slot in ``indices``.

        Raises:
            AttributeError: If the worlds have no such attribute.
        """
        return [getattr(self.worlds[w], attr_name) for w in self._worlds_of(indices)]

    def set_attr(self, attr_name: str, value: Any, indices: VecEnvIndices = None) -> None:
        """Set an attribute on the world of each slot in ``indices`` (shared by its slots)."""
        for w in sorted(set(self._worlds_of(indices))):
            setattr(self.worlds[w], attr_name, value)

    def env_method(
        self,
        method_name: str,
        *method_args: Any,
        indices: VecEnvIndices = None,
        **method_kwargs: Any,
    ) -> list[Any]:
        """Call a :class:`World` method once per world; one result per slot in ``indices``."""
        worlds = self._worlds_of(indices)
        results = {
            w: getattr(self.worlds[w], method_name)(*method_args, **method_kwargs)
            for w in sorted(set(worlds))
        }
        return [results[w] for w in worlds]

    def env_is_wrapped(self, wrapper_class: type[Any], indices: VecEnvIndices = None) -> list[bool]:
        """Slots are not gymnasium environments, so none is wrapped."""
        del wrapper_class
        return [False] * len(list(self._get_indices(indices)))
