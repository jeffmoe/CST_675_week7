"""Gate B: PPO against the best baseline, segment by segment (plan Sections 3.5, 4.3, 8).

In a segment (category x velocity) PPO passes only if, on the holdout year **and in
every stress scenario**, its mean total cost is lower than that of the segment's best
baseline (the lowest-cost baseline in that segment and scenario) at a fill rate no lower
than the baseline's minus ``evaluation.fill_rate_tolerance`` (0: equal or higher).

* A segment that passes everywhere is ``pass`` and the Hybrid policy uses PPO there.
* A segment that fails anywhere is ``fail``; the Hybrid uses its best baseline from the
  holdout base case.
* Without the stress runs PPO cannot pass: a segment that passes the base case is
  ``incomplete`` and also stays on its best baseline.

The floor grid is not a stress scenario (it is the plan 2.6 trade-off the company
chooses), so it does not enter the gate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

SegmentStats = Mapping[str, Mapping[str, Mapping[str, Mapping[str, float]]]]
"""``{scenario: {policy: {segment: {"cost": ..., "fill_rate": ...}}}}``."""

Verdict = Literal["pass", "fail", "incomplete"]


@dataclass(frozen=True)
class SegmentCheck:
    """PPO against the best baseline in one segment and scenario."""

    scenario: str
    segment: str
    best_baseline: str
    candidate_cost: float
    baseline_cost: float
    candidate_fill_rate: float
    baseline_fill_rate: float
    cheaper: bool
    fill_ok: bool

    @property
    def passed(self) -> bool:
        """Lower cost at an equal or higher fill rate."""
        return self.cheaper and self.fill_ok

    @property
    def saving_pct(self) -> float:
        """Cost saving against the baseline in percent."""
        if not self.baseline_cost:
            return 0.0
        return 100.0 * (self.baseline_cost - self.candidate_cost) / self.baseline_cost


@dataclass(frozen=True)
class SegmentVerdict:
    """Gate B result of one segment."""

    segment: str
    verdict: Verdict
    chosen_policy: str
    failed_in: tuple[str, ...]
    checks: tuple[SegmentCheck, ...] = field(default=())


@dataclass(frozen=True)
class GateResult:
    """Gate B over every segment.

    Attributes:
        candidate: The policy judged (``ppo``).
        scenarios: Scenarios that entered the gate.
        stress_evaluated: Whether the stress scenarios were run.
        segments: Verdict per segment.
    """

    candidate: str
    scenarios: tuple[str, ...]
    stress_evaluated: bool
    segments: tuple[SegmentVerdict, ...]

    @property
    def overall(self) -> str:
        """``pass`` (every segment), ``mixed`` (some), ``fail`` (none) or ``incomplete``."""
        verdicts = {s.verdict for s in self.segments}
        if verdicts == {"pass"}:
            return "pass"
        if "pass" in verdicts:
            return "mixed"
        if "incomplete" in verdicts:
            return "incomplete"
        return "fail"

    def choice(self) -> dict[str, str]:
        """Segment -> policy used by the Hybrid."""
        return {s.segment: s.chosen_policy for s in self.segments}

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form (``gate_b.json``)."""

        def check(c: SegmentCheck) -> dict[str, Any]:
            d = asdict(c)
            d["passed"] = c.passed
            d["saving_pct"] = c.saving_pct
            return {
                k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()
            }

        return {
            "gate": "B",
            "candidate": self.candidate,
            "overall": self.overall,
            "stress_evaluated": self.stress_evaluated,
            "scenarios": list(self.scenarios),
            "segments": {
                s.segment: {
                    "verdict": s.verdict,
                    "chosen_policy": s.chosen_policy,
                    "failed_in": list(s.failed_in),
                    "checks": [check(c) for c in s.checks],
                }
                for s in self.segments
            },
        }


def best_baseline(
    stats: Mapping[str, Mapping[str, Mapping[str, float]]], baselines: Sequence[str], segment: str
) -> str:
    """Baseline with the lowest mean cost in ``segment`` (ties: the first listed)."""
    present = [b for b in baselines if b in stats and segment in stats[b]]
    if not present:
        msg = f"no baseline has results for segment {segment!r}"
        raise ValueError(msg)
    return min(present, key=lambda b: stats[b][segment]["cost"])


def check_segment(  # noqa: PLR0917 - mirrors the plan's comparison
    stats: Mapping[str, Mapping[str, Mapping[str, float]]],
    scenario: str,
    segment: str,
    candidate: str,
    baselines: Sequence[str],
    tolerance: float,
) -> SegmentCheck:
    """Compare ``candidate`` with the best baseline in one segment of one scenario.

    A missing or NaN value never passes.
    """
    best = best_baseline(stats, baselines, segment)
    cand, base = stats[candidate][segment], stats[best][segment]
    cheaper = bool(cand["cost"] < base["cost"])
    fill_ok = bool(cand["fill_rate"] >= base["fill_rate"] - tolerance)
    return SegmentCheck(
        scenario=scenario,
        segment=segment,
        best_baseline=best,
        candidate_cost=cand["cost"],
        baseline_cost=base["cost"],
        candidate_fill_rate=cand["fill_rate"],
        baseline_fill_rate=base["fill_rate"],
        cheaper=cheaper,
        fill_ok=fill_ok,
    )


def gate_b(
    stats: SegmentStats,
    *,
    segments: Sequence[str],
    baselines: Sequence[str],
    candidate: str = "ppo",
    base_scenario: str = "base",
    stress_scenarios: Sequence[str] = (),
    tolerance: float = 0.0,
) -> GateResult:
    """Gate B for every segment.

    Args:
        stats: Mean cost and fill rate per scenario, policy and segment.
        segments: Segments to judge.
        baselines: Baseline names.
        candidate: Policy judged.
        base_scenario: The holdout base case.
        stress_scenarios: Stress scenarios run; empty means they were not run.
        tolerance: Allowed fill-rate shortfall.
    """
    scenarios = (base_scenario, *stress_scenarios)
    verdicts = []
    for seg in segments:
        checks = tuple(
            check_segment(stats[s], s, seg, candidate, baselines, tolerance) for s in scenarios
        )
        failed = tuple(c.scenario for c in checks if not c.passed)
        fallback = best_baseline(stats[base_scenario], baselines, seg)
        if failed:
            verdict: Verdict = "fail"
        elif not stress_scenarios:
            verdict = "incomplete"
        else:
            verdict = "pass"
        chosen = candidate if verdict == "pass" else fallback
        verdicts.append(SegmentVerdict(seg, verdict, chosen, failed, checks))
    return GateResult(candidate, scenarios, bool(stress_scenarios), tuple(verdicts))
