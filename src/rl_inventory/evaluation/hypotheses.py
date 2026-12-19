"""The five hypotheses of plan Section 7, each judged on the measured numbers.

Each check returns a :class:`Hypothesis` with the plan's statement, what was measured,
the plan's disproof condition and a status:

* ``supported``: the numbers meet the hypothesis;
* ``not supported``: they do not, including every borderline or mixed case;
* ``not evaluated``: the runs it needs were not made (``--stress`` off). This is not a
  pass either.

How each is operationalised (the plan states them in words):

* **H1**: PPO's mean holdout cost is no higher than the best baseline's and its fill rate
  no lower. Higher cost at a higher fill rate is a trade-off, not support.
* **H2**: Cost saving against the best baseline per velocity class (summing each
  category's segment, best baseline per segment). Supported only if medium has the
  largest saving, that saving is positive, and the spread between classes exceeds
  ``h2_uniform_tolerance_pp`` points (otherwise the gains are "uniform").
* **H3**: Raising the floor from 0.90 to 0.95 must raise PPO's worst-store fill rate and
  its total cost, each by a paired difference whose confidence interval lies above 0
  (or, with one replication, is positive).
* **H4**: With 85% warehouse supply and shocks on, the guarded PPO's cost increase over
  its own base case must be no larger than the best baseline's, and its floor breaches
  no more.
* **H5**: PPO's mean absolute SNAP gap across stores must be smaller than the best
  baseline's, by a paired difference whose confidence interval lies below 0 (or, with one
  replication, is negative). An overlapping interval counts as "the same".
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

Status = Literal["supported", "not supported", "not evaluated"]

STATEMENTS = {
    "H1": (
        "PPO matches or lowers total cost against the best baseline at an equal or higher fill rate"
    ),
    "H2": "Gains concentrate in medium-velocity items with event- or SNAP-driven demand",
    "H3": (
        "Raising the floor from 90% to 95% lifts the worst store's fill rate at a "
        "measurable added cost"
    ),
    "H4": "Under stress, PPO with its fallback loses no more than the best baseline",
    "H5": "The gap between fill rates on SNAP days and other days narrows",
}
DISPROVED_IF = {
    "H1": "PPO costs more than the best baseline at the same fill rate",
    "H2": "Gains are uniform, or largest for fast, steady sellers",
    "H3": "Higher floors change neither, which would mean the floor never binds",
    "H4": "PPO's stress losses exceed the baseline's",
    "H5": "The gap stays the same as or wider than the baseline's",
}
MEASURED_BY = {
    "H1": "Total cost and fill rate on the held-out year",
    "H2": "Cost difference by sales-speed and category segment",
    "H3": "Worst-store fill rate and total cost at 90%, 92.5%, and 95% floors",
    "H4": "Cost and floor breaches with 85% warehouse supply and injected shocks",
    "H5": "Fill rate on SNAP vs non-SNAP days, by store",
}
VELOCITIES = ("slow", "medium", "fast")


@dataclass(frozen=True)
class Hypothesis:
    """One hypothesis and its verdict."""

    id: str
    statement: str
    measured_by: str
    disproved_if: str
    status: Status
    measured: dict[str, Any]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form (NaN as None)."""
        d = asdict(self)
        d["measured"] = {
            k: None if isinstance(v, float) and math.isnan(v) else v
            for k, v in self.measured.items()
        }
        return d


def _make(hid: str, status: Status, measured: dict[str, Any], reason: str) -> Hypothesis:
    return Hypothesis(
        hid, STATEMENTS[hid], MEASURED_BY[hid], DISPROVED_IF[hid], status, measured, reason
    )


def _finite(*values: float) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def not_evaluated(hid: str, why: str) -> Hypothesis:
    """A hypothesis whose runs were not made."""
    return _make(hid, "not evaluated", {}, why)


def h1(
    ppo_cost: float, ppo_fill: float, best: str, best_cost: float, best_fill: float
) -> Hypothesis:
    """H1 on the holdout base case."""
    measured = {
        "ppo_total_cost": ppo_cost,
        "ppo_fill_rate": ppo_fill,
        "best_baseline": best,
        "best_baseline_total_cost": best_cost,
        "best_baseline_fill_rate": best_fill,
    }
    if not _finite(ppo_cost, ppo_fill, best_cost, best_fill):
        return _make("H1", "not supported", measured, "a measured value is missing")
    cheaper = ppo_cost <= best_cost
    fill_ok = ppo_fill >= best_fill
    if cheaper and fill_ok:
        return _make(
            "H1",
            "supported",
            measured,
            f"PPO cost {ppo_cost:.1f} <= {best_cost:.1f} at fill "
            f"rate {ppo_fill:.4f} >= {best_fill:.4f}",
        )
    parts = []
    if not cheaper:
        parts.append(f"PPO costs more ({ppo_cost:.1f} > {best_cost:.1f})")
    if not fill_ok:
        parts.append(f"PPO's fill rate is lower ({ppo_fill:.4f} < {best_fill:.4f})")
    return _make("H1", "not supported", measured, "; ".join(parts))


def h2(saving_by_velocity: Mapping[str, float], tolerance_pp: float) -> Hypothesis:
    """H2 from the cost saving (percent) of each velocity class."""
    measured: dict[str, Any] = {
        f"saving_pct_{v}": saving_by_velocity.get(v, math.nan) for v in VELOCITIES
    }
    values = {v: saving_by_velocity[v] for v in VELOCITIES if v in saving_by_velocity}
    if len(values) < 2 or not _finite(*values.values()):  # noqa: PLR2004
        return _make("H2", "not supported", measured, "fewer than two velocity classes measured")
    largest = max(values, key=lambda v: values[v])
    spread = max(values.values()) - min(values.values())
    measured.update(largest=largest, spread_pp=spread, uniform_tolerance_pp=tolerance_pp)
    if max(values.values()) <= 0:
        return _make("H2", "not supported", measured, "no velocity class shows a saving")
    if spread <= tolerance_pp:
        return _make("H2", "not supported", measured, f"gains are uniform (spread {spread:.2f} pp)")
    if largest != "medium":
        return _make("H2", "not supported", measured, f"gains are largest for {largest} sellers")
    if values["medium"] <= 0:
        return _make("H2", "not supported", measured, "medium sellers show no saving")
    return _make("H2", "supported", measured, f"medium sellers save most ({values['medium']:.2f}%)")


def _rises(diff_mean: float, diff_low: float | None) -> bool:
    if not _finite(diff_mean):
        return False
    if diff_low is None or not _finite(diff_low):
        return diff_mean > 0
    return diff_low > 0


def h3(
    by_floor: Mapping[float, Mapping[str, float]],
    fill_diff: tuple[float, float | None],
    cost_diff: tuple[float, float | None],
) -> Hypothesis:
    """H3 from PPO's worst-store fill rate and cost at each floor.

    Args:
        by_floor: ``{floor: {"worst_store_fill_rate": ..., "total_cost": ...}}``.
        fill_diff: Mean and lower CI bound of worst-store fill (0.95 floor - 0.90).
        cost_diff: Mean and lower CI bound of total cost (0.95 floor - 0.90).
    """
    measured: dict[str, Any] = {}
    for f in sorted(by_floor):
        measured[f"worst_store_fill_rate_at_{f:g}"] = by_floor[f]["worst_store_fill_rate"]
        measured[f"total_cost_at_{f:g}"] = by_floor[f]["total_cost"]
    measured.update(
        worst_fill_diff=fill_diff[0],
        worst_fill_diff_low=fill_diff[1],
        cost_diff=cost_diff[0],
        cost_diff_low=cost_diff[1],
    )
    fill_up, cost_up = _rises(*fill_diff), _rises(*cost_diff)
    if fill_up and cost_up:
        return _make("H3", "supported", measured, "worst-store fill rate and cost both rise")
    if not fill_up and not cost_up:
        return _make(
            "H3", "not supported", measured, "neither rises measurably: the floor does not bind"
        )
    which = (
        "cost rises but the worst store's fill rate does not"
        if cost_up
        else ("the worst store's fill rate rises but cost does not rise measurably")
    )
    return _make("H3", "not supported", measured, which)


def h4(guarded: Mapping[str, float], best: str, baseline: Mapping[str, float]) -> Hypothesis:
    """H4 from base and stress cost and stress breaches.

    Args:
        guarded: ``base_cost``, ``stress_cost``, ``stress_breaches`` of PPO with fallback.
        best: Name of the best baseline (base case).
        baseline: The same keys for that baseline.
    """
    loss_g = guarded["stress_cost"] - guarded["base_cost"]
    loss_b = baseline["stress_cost"] - baseline["base_cost"]
    measured: dict[str, Any] = {
        "ppo_guarded_base_cost": guarded["base_cost"],
        "ppo_guarded_stress_cost": guarded["stress_cost"],
        "ppo_guarded_loss": loss_g,
        "ppo_guarded_stress_breaches": guarded["stress_breaches"],
        "best_baseline": best,
        "best_baseline_base_cost": baseline["base_cost"],
        "best_baseline_stress_cost": baseline["stress_cost"],
        "best_baseline_loss": loss_b,
        "best_baseline_stress_breaches": baseline["stress_breaches"],
    }
    if not _finite(loss_g, loss_b, guarded["stress_breaches"], baseline["stress_breaches"]):
        return _make("H4", "not supported", measured, "a measured value is missing")
    problems = []
    if loss_g > loss_b:
        problems.append(f"PPO's stress loss {loss_g:.1f} exceeds the baseline's {loss_b:.1f}")
    if guarded["stress_breaches"] > baseline["stress_breaches"]:
        problems.append(
            f"more floor breaches ({guarded['stress_breaches']:g} > "
            f"{baseline['stress_breaches']:g})"
        )
    if problems:
        return _make("H4", "not supported", measured, "; ".join(problems))
    return _make("H4", "supported", measured, f"stress loss {loss_g:.1f} <= {loss_b:.1f}")


def h5(
    ppo_gap: float,
    best: str,
    best_gap: float,
    gap_diff: tuple[float, float | None],
    by_store: Mapping[str, Mapping[str, float]] | None = None,
) -> Hypothesis:
    """H5 from the mean absolute SNAP gap across stores (PPO against the best baseline).

    Args:
        ppo_gap: PPO's mean absolute SNAP gap.
        best: Name of the best baseline.
        best_gap: The baseline's mean absolute SNAP gap.
        gap_diff: Mean and upper CI bound of the paired difference ``ppo - best``.
        by_store: Optional per-store gaps per policy, recorded as measured values.
    """
    measured: dict[str, Any] = {
        "ppo_snap_gap_mean_abs": ppo_gap,
        "best_baseline": best,
        "best_baseline_snap_gap_mean_abs": best_gap,
        "gap_diff": gap_diff[0],
        "gap_diff_high": gap_diff[1],
    }
    for store, gaps in (by_store or {}).items():
        for policy, gap in gaps.items():
            measured[f"snap_gap.{store}.{policy}"] = gap
    if not _finite(ppo_gap, best_gap):
        return _make("H5", "not supported", measured, "a measured value is missing")
    if ppo_gap >= best_gap:
        return _make("H5", "not supported", measured, f"gap {ppo_gap:.4f} >= {best_gap:.4f}")
    mean, high = gap_diff
    if _rises(-mean, None if high is None else -high):
        return _make("H5", "supported", measured, f"gap {ppo_gap:.4f} < {best_gap:.4f}")
    return _make(
        "H5",
        "not supported",
        measured,
        f"gap {ppo_gap:.4f} < {best_gap:.4f} but the paired interval includes 0",
    )
