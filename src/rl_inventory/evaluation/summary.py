"""``summary.md``: the evaluation's numbers, gate, hypotheses, strengths and weaknesses.

Every number of the report appears in a table. The strengths and weaknesses come from
fixed rules on the report, with thresholds from ``evaluation.diagnostics``: low action
entropy or one dominant action (a stuck policy), a large share at the largest ``k`` or
many days of cover held (hoarding), segments and stress scenarios where a baseline wins,
floor breaches, stores below the floor and hypotheses not supported. A rule that cannot
be checked says so rather than passing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from rl_inventory.figure_style import ordered, policy_label

Report = Mapping[str, Any]
BASE = "base"
PPO = "ppo"
GUARDED = "ppo_guarded"
HYBRID = "hybrid"


# --- formatting -------------------------------------------------------------------------


def _num(value: Any, digits: int = 1) -> str:
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "n/a"
    return f"{float(value):,.{digits}f}"


def _ci(stat: Mapping[str, Any] | None, digits: int = 1) -> str:
    if not stat:
        return "n/a"
    mean = _num(stat.get("mean"), digits)
    if stat.get("low") is None or stat.get("high") is None:
        return mean
    return f"{mean} [{_num(stat['low'], digits)}, {_num(stat['high'], digits)}]"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return [*lines, ""]


def _stat(report: Report, scenario: str, policy: str, metric: str) -> Mapping[str, Any] | None:
    try:
        value: Mapping[str, Any] = report["scenarios"][scenario]["policies"][policy][metric]
    except KeyError:
        return None
    return value


def _mean(report: Report, scenario: str, policy: str, metric: str) -> float:
    s = _stat(report, scenario, policy, metric)
    return math.nan if s is None or s.get("mean") is None else float(s["mean"])


def _paired(report: Report, scenario: str, policy: str, metric: str) -> Mapping[str, Any] | None:
    try:
        value: Mapping[str, Any] = report["scenarios"][scenario]["paired"][policy][metric]
    except KeyError:
        return None
    return value


def _policies(report: Report, scenario: str = BASE) -> list[str]:
    return ordered(list(report.get("scenarios", {}).get(scenario, {}).get("policies", {})))


# --- sections ---------------------------------------------------------------------------


def header(report: Report) -> list[str]:
    """Title and run facts."""
    h = report.get("holdout", {})
    level = round(100 * float(report.get("confidence", 0.95)))
    return [
        f"# Evaluation {report.get('run_id', '')}",
        "",
        f"- Model: `{report.get('model', '')}` ({report.get('algo', 'ppo')})",
        f"- Holdout: {h.get('start')} to {h.get('end')} ({h.get('days')} days), "
        f"{report.get('n_pairs')} store-item pairs, {len(report.get('stores', []))} stores",
        f"- Replications: {report.get('replications')} with common random numbers across "
        f"policies; intervals are two-sided {level}% t intervals",
        f"- Stress scenarios: {'run' if report.get('stress_evaluated') else 'not run'}",
        f"- Fixed order cost K: {_num(report.get('fixed_order_cost'), 4)}; "
        f"floor {_num(report.get('floor'), 3)}",
        "- The Hybrid policy is chosen per segment from the Gate B result on this same "
        "holdout year, so its holdout numbers are optimistic.",
        "",
    ]


def gate_section(report: Report) -> list[str]:
    """Gate B verdicts per segment."""
    gate = report.get("gate", {})
    lines = [
        "## Gate B",
        "",
        f"Overall: **{gate.get('overall', 'n/a')}** (candidate `{gate.get('candidate', PPO)}`; "
        f"stress {'evaluated' if gate.get('stress_evaluated') else 'not evaluated'}; "
        f"scenarios judged: {len(gate.get('scenarios', []))}).",
        "",
    ]
    rows = []
    for seg, s in gate.get("segments", {}).items():
        base: Mapping[str, Any] = next(
            (c for c in s.get("checks", []) if c.get("scenario") == BASE), {}
        )
        rows.append(
            [
                seg,
                s.get("verdict", ""),
                policy_label(s.get("chosen_policy", "")),
                _num(base.get("saving_pct"), 2) + "%",
                ", ".join(s.get("failed_in", [])) or "-",
            ]
        )
    lines += _table(["Segment", "Verdict", "Hybrid uses", "Base-case saving", "Failed in"], rows)
    return lines


def hypotheses_section(report: Report) -> list[str]:
    """H1 to H5 with their verdicts."""
    rows = [
        [h["id"], h["statement"], f"**{h['status']}**", h.get("reason", ""), h["disproved_if"]]
        for h in report.get("hypotheses", [])
    ]
    return [
        "## Hypotheses (plan Section 7)",
        "",
        *_table(["", "Hypothesis", "Status", "Measured", "Disproved if"], rows),
    ]


def policy_section(report: Report) -> list[str]:
    """Every chain metric per policy on the base case."""
    s = report.get("scenarios", {}).get(BASE, {})
    best = s.get("best_baseline", "")
    lines = [
        "## Holdout results (base case)",
        "",
        f"Best baseline: **{policy_label(best)}** (lowest mean total cost).",
        "",
    ]
    metrics = [
        ("total_cost", "Total cost", 1),
        ("holding_cost", "Holding", 1),
        ("lost_sales_cost", "Lost sales", 1),
        ("ordering_cost", "Ordering", 1),
        ("fill_rate", "Fill rate", 4),
        ("worst_store_fill_rate", "Worst store", 4),
        ("floor_breaches", "Floor breaches", 1),
        ("floor_shortfall_events", "Shortfall events", 1),
        ("orders_per_pair_week", "Orders / pair-week", 2),
        ("days_of_cover_held", "Days of cover held", 2),
        ("cumulative_reward", "Cumulative reward", 2),
        ("snap_gap_mean_abs", "Mean abs SNAP gap", 4),
    ]
    rows = []
    for p in _policies(report):
        row = [policy_label(p)]
        row += [_ci(_stat(report, BASE, p, m), d) for m, _, d in metrics]
        row.append(_num(s.get("saving_pct", {}).get(p), 2) + "%")
        rows.append(row)
    lines += _table(["Policy", *[label for _, label, _ in metrics], "Saving vs best"], rows)
    lines += ["### Paired differences against the best baseline", ""]
    diff_metrics = [
        ("total_cost", "Total cost", 1),
        ("fill_rate", "Fill rate", 4),
        ("worst_store_fill_rate", "Worst store", 4),
        ("floor_breaches", "Floor breaches", 1),
        ("orders_per_pair_week", "Orders / pair-week", 2),
    ]
    rows = [
        [policy_label(p), *[_ci(_paired(report, BASE, p, m), d) for m, _, d in diff_metrics]]
        for p in _policies(report)
        if p != best
    ]
    lines += _table(["Policy - best", *[label for _, label, _ in diff_metrics]], rows)
    return lines


def store_section(report: Report) -> list[str]:
    """Fill rate and SNAP gap per store."""
    policies = _policies(report)
    stores = report.get("stores", [])
    lines = ["## Stores", "", "Fill rate per store (mean [CI]):", ""]
    rows = [
        [s, *[_ci(_stat(report, BASE, p, f"store.{s}.fill_rate"), 4) for p in policies]]
        for s in stores
    ]
    lines += _table(["Store", *[policy_label(p) for p in policies]], rows)
    lines += ["SNAP-day minus non-SNAP-day fill rate per store:", ""]
    rows = [
        [s, *[_num(_mean(report, BASE, p, f"store.{s}.snap_gap"), 4) for p in policies]]
        for s in stores
    ]
    lines += _table(["Store", *[policy_label(p) for p in policies]], rows)
    return lines


def segment_section(report: Report) -> list[str]:
    """Cost, fill rate and PPO's saving per segment."""
    policies = _policies(report)
    savings = report.get("segment_saving_pct", {}).get(PPO, {})
    verdicts = report.get("gate", {}).get("segments", {})
    rows = []
    for seg in report.get("segments", []):
        row = [seg]
        row += [_num(_mean(report, BASE, p, f"segment.{seg}.total_cost")) for p in policies]
        row.append(_num(_mean(report, BASE, PPO, f"segment.{seg}.fill_rate"), 4))
        row.append(_num(savings.get(seg), 2) + "%")
        row.append(verdicts.get(seg, {}).get("verdict", "n/a"))
        rows.append(row)
    return [
        "## Segments (category / velocity)",
        "",
        "Mean total cost per segment:",
        "",
        *_table(
            ["Segment", *[policy_label(p) for p in policies], "PPO fill", "PPO saving", "Gate B"],
            rows,
        ),
    ]


def scenario_section(report: Report, group_filter: str | None, title: str) -> list[str]:
    """PPO against the best baseline in each scenario of a group (or every stress one)."""
    rows = []
    for name, s in report.get("scenarios", {}).items():
        group = s.get("group")
        if group_filter is not None and group != group_filter:
            continue
        if group_filter is None and group in (BASE, "floor"):
            continue
        best = s.get("best_baseline", "")
        rows.append(
            [
                name,
                policy_label(best),
                _ci(_stat(report, name, PPO, "total_cost")),
                _ci(_stat(report, name, best, "total_cost")),
                _num(s.get("saving_pct", {}).get(PPO), 2) + "%",
                _num(_mean(report, name, PPO, "fill_rate"), 4),
                _num(_mean(report, name, best, "fill_rate"), 4),
                _num(_mean(report, name, PPO, "worst_store_fill_rate"), 4),
                _num(_mean(report, name, GUARDED, "total_cost")),
                _num(_mean(report, name, PPO, "floor_breaches")),
            ]
        )
    if not rows:
        return [f"## {title}", "", "Not run.", ""]
    return [
        f"## {title}",
        "",
        *_table(
            [
                "Scenario",
                "Best baseline",
                "PPO cost",
                "Best cost",
                "PPO saving",
                "PPO fill",
                "Best fill",
                "PPO worst store",
                "PPO + fallback cost",
                "PPO breaches",
            ],
            rows,
        ),
    ]


def diagnostics_section(report: Report) -> list[str]:
    """Action diagnostics of the learned policies."""
    rows = []
    for p, d in report.get("diagnostics", {}).items():
        rows.append(
            [
                policy_label(p),
                _num(d.get("entropy_bits"), 2),
                _num(d.get("top_k"), 0),
                _num(d.get("top_share"), 3),
                _num(d.get("share_k0"), 3),
                _num(d.get("share_kmax"), 3),
                _num(d.get("days_of_cover_held"), 2),
                _num(d.get("fallback_share"), 3),
                _num(d.get("fallback_switches"), 1),
            ]
        )
    return [
        "## Policy diagnostics (base case)",
        "",
        *_table(
            [
                "Policy",
                "Entropy (bits)",
                "Top k",
                "Top share",
                "Share k=0",
                "Share k=max",
                "Days of cover held",
                "Fallback share",
                "Switches to fallback",
            ],
            rows,
        ),
    ]


def importance_section(report: Report) -> list[str]:
    """Top permutation importances."""
    rows = [
        [str(i + 1), r["feature"], _num(r["mean_abs_change"], 3), _num(r["share_changed"], 3)]
        for i, r in enumerate(report.get("feature_importance", []))
    ]
    lines = [
        "## Feature importance (PPO)",
        "",
        f"Permutation importance over {report.get('explain_states', 0)} holdout states: the "
        "mean change of the chosen k (days) when one feature is shuffled. SHAP is the planned "
        "production method; this is the lightweight version.",
        "",
    ]
    return [*lines, *_table(["#", "Feature", "Mean |change in k|", "Share changed"], rows)]


# --- strengths and weaknesses -----------------------------------------------------------


Notes = tuple[list[str], list[str]]


def _cost_rules(report: Report, best: str) -> Notes:
    good: list[str] = []
    bad: list[str] = []
    base = report.get("scenarios", {}).get(BASE, {})
    saving = base.get("saving_pct", {}).get(PPO)
    diff = _paired(report, BASE, PPO, "total_cost") or {}
    if saving is None:
        bad.append("PPO's cost saving could not be computed.")
    elif saving > 0:
        sure = diff.get("high") is not None and diff["high"] < 0
        tail = (
            " and the paired interval of the difference excludes 0."
            if sure
            else ", but the paired interval of the difference includes 0."
        )
        good.append(
            f"PPO costs {saving:.2f}% less than the best baseline ({policy_label(best)}){tail}"
        )
    else:
        bad.append(f"PPO costs {-saving:.2f}% more than the best baseline ({policy_label(best)}).")
    return good, bad


def _service_rules(report: Report, best: str) -> Notes:
    good: list[str] = []
    bad: list[str] = []
    ppo_fill = _mean(report, BASE, PPO, "fill_rate")
    best_fill = _mean(report, BASE, best, "fill_rate")
    if math.isfinite(ppo_fill) and math.isfinite(best_fill):
        (good if ppo_fill >= best_fill else bad).append(
            f"PPO's fill rate is {ppo_fill:.4f} against {best_fill:.4f} for the best baseline."
        )
    floor = report.get("floor")
    worst = _mean(report, BASE, PPO, "worst_store_fill_rate")
    if floor is not None and math.isfinite(worst) and worst < float(floor):
        bad.append(
            f"PPO's worst store fill rate {worst:.4f} is below the {float(floor):.0%} floor."
        )
    ppo_b = _mean(report, BASE, PPO, "floor_breaches")
    best_b = _mean(report, BASE, best, "floor_breaches")
    if math.isfinite(ppo_b) and math.isfinite(best_b):
        (good if ppo_b <= best_b else bad).append(
            f"Floor breaches: PPO {ppo_b:.1f} against {best_b:.1f} for the best baseline."
        )
    return good, bad


def _action_rules(report: Report) -> Notes:
    good: list[str] = []
    bad: list[str] = []
    t = report.get("thresholds", {})
    d = report.get("diagnostics", {}).get(PPO, {})
    entropy, top, kmax = d.get("entropy_bits"), d.get("top_share"), d.get("share_kmax")
    min_entropy = t.get("min_entropy_bits", 0.0)
    max_top = t.get("max_top_action_share", 1.0)
    if entropy is None:
        bad.append("Action diagnostics are missing for PPO.")
        return good, bad
    if entropy < min_entropy:
        bad.append(f"Low action entropy ({entropy:.2f} bits): PPO is close to a single action.")
    if top is not None and top > max_top:
        bad.append(f"PPO picks k = {d.get('top_k', 0):.0f} on {top:.0%} of pair-days: stuck.")
    if kmax is not None and kmax > t.get("max_share_at_max_k", 1.0):
        bad.append(f"Hoarding: k = {t.get('max_days_of_cover')} on {kmax:.0%} of pair-days.")
    held = d.get("days_of_cover_held")
    if held is not None and held > t.get("hoarding_days_of_cover", math.inf):
        bad.append(f"Hoarding: PPO holds {held:.1f} days of cover on average.")
    if entropy >= min_entropy and (top or 0.0) <= max_top:
        good.append(f"PPO uses a spread of targets (entropy {entropy:.2f} bits).")
    return good, bad


def _gate_rules(report: Report) -> Notes:
    good: list[str] = []
    bad: list[str] = []
    segs = report.get("gate", {}).get("segments", {})
    won = [s for s, v in segs.items() if v.get("verdict") == "pass"]
    lost = [s for s, v in segs.items() if v.get("verdict") == "fail"]
    if won:
        good.append("PPO passes Gate B in: " + ", ".join(won) + ".")
    if lost:
        bad.append("Baselines win (Gate B fails) in: " + ", ".join(lost) + ".")
    if segs and not won and not lost:
        bad.append("Gate B is incomplete: stress scenarios were not run.")
    losses = [
        n
        for n, s in report.get("scenarios", {}).items()
        if s.get("group") not in (BASE, "floor") and (s.get("saving_pct", {}).get(PPO) or 0) <= 0
    ]
    if losses:
        bad.append("PPO costs more than the best baseline under: " + ", ".join(losses) + ".")
    for h in report.get("hypotheses", []):
        if h["status"] == "supported":
            good.append(f"{h['id']} supported: {h['reason']}.")
        else:
            bad.append(f"{h['id']} {h['status']}: {h['reason']}.")
    return good, bad


def strengths_and_weaknesses(report: Report) -> Notes:
    """Rule-based observations: (strengths, weaknesses)."""
    best = report.get("scenarios", {}).get(BASE, {}).get("best_baseline", "")
    good: list[str] = []
    bad: list[str] = []
    for g, b in (
        _cost_rules(report, best),
        _service_rules(report, best),
        _action_rules(report),
        _gate_rules(report),
    ):
        good += g
        bad += b
    return good, bad


def build_summary(report: Report) -> str:
    """The whole ``summary.md`` text."""
    good, bad = strengths_and_weaknesses(report)
    lines = [
        *header(report),
        *gate_section(report),
        *hypotheses_section(report),
        *policy_section(report),
        *store_section(report),
        *segment_section(report),
        *scenario_section(report, "floor", "Floors (plan 2.6)"),
        *scenario_section(report, None, "Stress scenarios (plan 2.7)"),
        *diagnostics_section(report),
        *importance_section(report),
        "## Strengths",
        "",
        *([f"- {g}" for g in good] or ["- None found."]),
        "",
        "## Weaknesses",
        "",
        *([f"- {b}" for b in bad] or ["- None found."]),
        "",
        "## Figures",
        "",
        *[f"- `figures/{f}`" for f in report.get("figures", [])],
        "",
    ]
    return "\n".join(lines)


def write_summary(report: Report, path: Path) -> Path:
    """Write ``summary.md``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_summary(report), encoding="utf-8", newline="\n")
    return path
