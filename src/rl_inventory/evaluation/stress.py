"""Stress scenarios: one assumption at a time from the base case (plan Sections 2.7, 4.3).

Every scenario is the base config with one change:

====================  =====================================  =============================
Group                 Values                                 From
====================  =====================================  =============================
``holding_rate``      0.15, 0.40                             ``evaluation.stress``
``gross_margin``      0.14, 0.34                             ``evaluation.stress``
``goodwill_beta``     0, 0.5, 1                              ``costs.goodwill_beta_grid``
``fixed_order_cost``  K x 0.5, K x 2                         ``costs`` stress multipliers
``late_rate``         0.05, 0.20                             ``evaluation.stress``
``base_lead_days``    1, 4                                   ``evaluation.stress``
``warehouse``         0.85, 0.90, 0.95, 1.00                 ``evaluation.stress``
``smoothing_cap``     0.15, 0.40, none                       ``evaluation.stress``
``floor``             0.90, 0.925, 0.95                      ``env.floor_report_grid``
``shocks``            on (a shock every replication), off    ``evaluation.stress``
====================  =====================================  =============================

``h4`` adds the one combined scenario plan Section 7 asks for: 85% warehouse supply
with shocks on. A scenario equal to the base case (beta 0.5, warehouse 0.95, floor
0.90, shocks off) is kept in its group for the tables and reuses the base runs. The
floor group always runs, since plan 2.6 reports every result at the three floors; the
rest runs with ``--stress``. The in-transit pipeline (``env.transit_slots``) is fixed,
so the trained observation layout holds for lead time 4 plus delays.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from rl_inventory.config import Config

BASE = "base"


@dataclass(frozen=True)
class Scenario:
    """One evaluation setting.

    Attributes:
        name: Unique name, e.g. ``holding_rate=0.15``.
        group: The assumption varied (``base`` for the base case).
        label: Value shown in tables and figures.
        overrides: Dotted config paths and their values.
        shocks: Whether a demand shock is injected in every replication.
    """

    name: str
    group: str
    label: str
    overrides: tuple[tuple[str, Any], ...] = field(default=())
    shocks: bool = False

    def apply(self, config: Config) -> Config:
        """``config`` with this scenario's overrides, validated."""
        data = config.model_dump(mode="python")
        for path, value in self.overrides:
            node = data
            *parents, last = path.split(".")
            for key in parents:
                node = node[key]
            node[last] = value
        return Config.model_validate(data)

    def key(self, config: Config) -> str:
        """Identity of the simulated setting: equal keys give equal runs."""
        applied = self.apply(config).model_dump(mode="json")
        return json.dumps({"config": applied, "shocks": self.shocks}, sort_keys=True)


def base_case() -> Scenario:
    """The holdout year with the base-case settings."""
    return Scenario(name=BASE, group=BASE, label="base")


def _fmt(value: float) -> str:
    return f"{value:g}"


def floor_scenarios(config: Config) -> list[Scenario]:
    """One scenario per floor of ``env.floor_report_grid`` (plan 2.6, H3)."""
    return [
        Scenario(f"floor={_fmt(f)}", "floor", _fmt(f), (("env.floor", f),))
        for f in config.env.floor_report_grid
    ]


def stress_scenarios(config: Config) -> list[Scenario]:
    """Every one-at-a-time stress scenario except the floors, then the H4 combination.

    ``config`` must carry a calibrated ``costs.fixed_order_cost``.
    """
    s = config.evaluation.stress
    out: list[Scenario] = []

    def add(group: str, path: str, values: tuple[Any, ...]) -> None:
        for v in values:
            out.append(Scenario(f"{group}={_fmt(v)}", group, _fmt(v), ((path, v),)))

    add("holding_rate", "costs.holding_rate", s.holding_rate)
    add("gross_margin", "costs.gross_margin", s.gross_margin)
    add("goodwill_beta", "costs.goodwill_beta", config.costs.goodwill_beta_grid)
    k = config.costs.fixed_order_cost or 0.0
    for m in config.costs.fixed_order_cost_stress_multipliers:
        out.append(
            Scenario(
                f"fixed_order_cost=x{_fmt(m)}",
                "fixed_order_cost",
                f"K x{_fmt(m)}",
                (("costs.fixed_order_cost", k * m),),
            )
        )
    add("late_rate", "env.lead_time.late_rate", s.late_rate)
    add("base_lead_days", "env.lead_time.base_days", s.base_lead_days)
    add("warehouse", "env.warehouse.fill_rate", s.warehouse_fill_rate)
    for cap in s.smoothing_cap:
        if cap is None:
            out.append(
                Scenario(
                    "smoothing_cap=none",
                    "smoothing_cap",
                    "none",
                    (("env.smoothing.enabled", False),),
                )
            )
        else:
            out.append(
                Scenario(
                    f"smoothing_cap={_fmt(cap)}",
                    "smoothing_cap",
                    _fmt(cap),
                    (("env.smoothing.cap", cap), ("env.smoothing.enabled", True)),
                )
            )
    shocks = (("env.shocks.probability", s.shock_probability),)
    out.append(Scenario("shocks=on", "shocks", "on", shocks, shocks=True))
    out.append(Scenario("shocks=off", "shocks", "off"))
    out.append(
        Scenario(
            "h4=warehouse+shocks",
            "h4",
            f"warehouse {_fmt(s.h4_warehouse_fill_rate)} + shocks",
            (("env.warehouse.fill_rate", s.h4_warehouse_fill_rate), *shocks),
            shocks=True,
        )
    )
    return out


def scenario_plan(config: Config, *, stress: bool) -> list[Scenario]:
    """Base case, the floor grid and, with ``stress``, every stress scenario."""
    plan = [base_case(), *floor_scenarios(config)]
    if stress:
        plan += stress_scenarios(config)
    names = [s.name for s in plan]
    if len(set(names)) != len(names):
        msg = f"duplicate scenario names in {names}"
        raise ValueError(msg)
    return plan
