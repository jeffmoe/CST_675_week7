"""A synthetic evaluation report built with the real aggregation code.

Runs are hand-built :class:`Trajectory` objects (no simulator, no model), so tests of
the figures and the summary see the same report layout ``rl-inventory evaluate`` writes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from fixtures import engine_factory as ef
from rl_inventory.config import Config
from rl_inventory.evaluation import pipeline as pl
from rl_inventory.evaluation.metrics import Trajectory, run_metrics
from rl_inventory.evaluation.runner import GUARDED, HYBRID, PPO, Runs
from rl_inventory.evaluation.stress import Scenario, scenario_plan

STORES = np.array(["CA_1", "CA_1", "TX_1", "TX_1"])
CATS = np.array(["FOODS", "HOBBIES", "FOODS", "HOBBIES"])
VELOCITY = np.array(["slow", "fast", "slow", "fast"])
SEGMENTS = ["FOODS/slow", "HOBBIES/fast"]
POLICIES = ("base_stock", "ss", "capped_base_stock", "newsvendor", PPO, GUARDED, HYBRID)
# Cost scale per policy and segment column: PPO is cheap in FOODS/slow only.
SCALE = {
    "base_stock": (1.0, 1.0),
    "ss": (1.1, 0.9),
    "capped_base_stock": (1.2, 1.2),
    "newsvendor": (1.3, 1.1),
    PPO: (0.6, 1.4),
    GUARDED: (0.65, 1.3),
    HYBRID: (0.6, 0.9),
}


def trajectory(policy: str, rng: np.random.Generator, *, shock: bool, days: int = 14) -> Trajectory:
    """One run of ``policy``; shocked runs lose more sales."""
    n = len(STORES)
    demand = rng.poisson(6.0, size=(days, n))
    lost = rng.binomial(demand, 0.15 if shock else 0.02)
    scale = np.array([SCALE[policy][0 if c == "FOODS" else 1] for c in CATS])
    learned = policy in (PPO, GUARDED)
    return Trajectory(
        demand=demand,
        sales=demand - lost,
        on_hand=rng.integers(0, 40, size=(days, n)),
        orders=rng.integers(0, 2, size=(days, n)) * 10,
        shipped=rng.integers(0, 2, size=(days, n)) * 10,
        holding_cost=rng.uniform(0.5, 1.0, size=(days, n)) * scale,
        lost_sales_cost=lost * 0.8 * scale,
        ordering_cost=rng.uniform(0.0, 0.5, size=(days, n)) * scale,
        snap=np.tile((np.arange(days) % 3 == 0)[:, None], (1, n)),
        store_id=STORES,
        cat_id=CATS,
        segment=VELOCITY,
        mu=np.full(n, 6.0),
        unit_price=np.full(n, 2.0),
        floor_breaches=int(shock),
        floor_shortfall_events=0,
        max_days_of_cover=21,
        actions=rng.integers(3, 12, size=(days, n)) if learned else None,
        fallback=(rng.random((days, n)) < 0.1) if policy == GUARDED else None,
    )


def synthetic_runs(plan: list[Scenario], replications: int, seed: int = 0) -> dict[str, Runs]:
    """Runs of every policy in every scenario, with common seeds per replication."""
    runs: dict[str, Runs] = {}
    for s in plan:
        runs[s.name] = {}
        for p in POLICIES:
            reps = []
            for r in range(replications):
                rng = np.random.default_rng([seed, r, POLICIES.index(p)])
                m = run_metrics(trajectory(p, rng, shock=s.shocks))
                if p == GUARDED:
                    m["fallback_switches"] = float(r)
                m["replication"] = float(r)
                reps.append(m)
            runs[s.name][p] = reps
    return runs


def config() -> Config:
    """Base config with a fixed K."""
    return ef.config("costs.fixed_order_cost=0.5")


def report(*, stress: bool = True, replications: int = 3) -> dict[str, Any]:
    """A full report dict, as ``metrics.json`` holds it."""
    cfg = config()
    plan = scenario_plan(cfg, stress=stress)
    if stress:  # keep the fixture small: one stress value per group
        kept: list[Scenario] = []
        seen: set[str] = set()
        for s in plan:
            if s.group in {"base", "floor"} or s.group not in seen:
                kept.append(s)
                seen.add(s.group)
        plan = kept
    runs = synthetic_runs(plan, replications)
    summaries = pl.summarize_all(plan, runs, cfg)
    stores = sorted(set(STORES.tolist()))
    gate = pl.run_gate(plan, summaries, SEGMENTS, cfg)
    hypotheses = pl.evaluate_hypotheses(plan, runs, summaries, SEGMENTS, stores, cfg)
    importance = pd.DataFrame(
        {
            "feature": [f"f{i}" for i in range(20)],
            "mean_abs_change": np.linspace(2.0, 0.1, 20),
            "std_abs_change": np.full(20, 0.1),
            "share_changed": np.linspace(0.5, 0.01, 20),
        }
    )
    return pl.build_report(
        cfg,
        summaries,
        gate,
        hypotheses,
        importance,
        meta={
            "run_id": "fixture",
            "model": "model/best_model.zip",
            "algo": "ppo",
            "replications": replications,
            "holdout": {"start": "2016-04-25", "end": "2016-05-08", "days": 14},
            "n_pairs": len(STORES),
            "stores": stores,
            "segments": SEGMENTS,
            "stress_evaluated": stress,
            "explain_states": 100,
        },
    )
