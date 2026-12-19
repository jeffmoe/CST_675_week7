"""Evaluation figures, drawn from the report dict (``metrics.json``).

Every function takes the report and the output folder, writes one PNG and returns its
path, or None when the report lacks the data (for example the stress figure without
``--stress``). Figures use :class:`matplotlib.figure.Figure` directly (no pyplot), the
shared style of :mod:`rl_inventory.figure_style`, labelled axes with units, and a
legend whenever there is more than one series.

Intervals are the report's two-sided confidence intervals over replications.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import TwoSlopeNorm
from matplotlib.figure import Figure

from rl_inventory.figure_style import (
    BLUE_RAMP,
    DIVERGING,
    DPI,
    INK,
    INK_SECONDARY,
    ordered,
    policy_color,
    policy_label,
    style_axes,
)

logger = logging.getLogger(__name__)

Report = Mapping[str, Any]
VELOCITIES = ("slow", "medium", "fast")
COMPONENTS = (
    ("holding_cost", "Holding"),
    ("lost_sales_cost", "Lost sales"),
    ("ordering_cost", "Ordering"),
)
BASE = "base"


def _stat(report: Report, scenario: str, policy: str, metric: str) -> Mapping[str, Any] | None:
    try:
        value: Mapping[str, Any] = report["scenarios"][scenario]["policies"][policy][metric]
    except KeyError:
        return None
    return value


def _mean(report: Report, scenario: str, policy: str, metric: str) -> float:
    s = _stat(report, scenario, policy, metric)
    return math.nan if s is None or s.get("mean") is None else float(s["mean"])


def _err(s: Mapping[str, Any] | None) -> tuple[float, float]:
    """Lower and upper error-bar lengths (0 when the interval is undefined)."""
    if s is None or s.get("low") is None or s.get("high") is None:
        return 0.0, 0.0
    return float(s["mean"]) - float(s["low"]), float(s["high"]) - float(s["mean"])


def _policies(report: Report, scenario: str = BASE) -> list[str]:
    present = list(report.get("scenarios", {}).get(scenario, {}).get("policies", {}))
    return ordered(present)


def _subtitle(report: Report) -> str:
    level = round(100 * float(report.get("confidence", 0.95)))
    return f"mean of {report.get('replications', '?')} replications, {level}% CI"


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    logger.info("wrote %s", path)
    return path


def _legend(ax: Axes, **kwargs: Any) -> None:
    ax.legend(frameon=False, labelcolor=INK_SECONDARY, fontsize=8, **kwargs)


def cost_by_policy(report: Report, out_dir: Path) -> Path | None:
    """Total holdout cost per policy with confidence intervals."""
    policies = _policies(report)
    if not policies:
        return None
    stats = [_stat(report, BASE, p, "total_cost") for p in policies]
    means = [_mean(report, BASE, p, "total_cost") for p in policies]
    errs = np.asarray([_err(s) for s in stats]).T
    fig = Figure(figsize=(8, 4.5))
    ax = fig.add_subplot()
    x = np.arange(len(policies))
    ax.bar(
        x,
        means,
        width=0.6,
        color=[policy_color(p) for p in policies],
        edgecolor="white",
        linewidth=2,
        yerr=errs,
        ecolor=INK_SECONDARY,
        capsize=3,
    )
    for xi, m in zip(x, means, strict=True):
        if math.isfinite(m):
            ax.annotate(
                f"{m:,.0f}",
                (xi, m),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                color=INK,
            )
    ax.set_xticks(x, [policy_label(p) for p in policies], rotation=20, ha="right")
    ax.set_ylabel("Total cost (currency units)")
    ax.set_title(f"Total cost on the holdout year ({_subtitle(report)})")
    style_axes(ax)
    return _save(fig, out_dir / "cost_by_policy.png")


def cost_components_by_policy(report: Report, out_dir: Path) -> Path | None:
    """Holding, lost-sales and ordering cost per policy, stacked."""
    policies = _policies(report)
    if not policies:
        return None
    fig = Figure(figsize=(8, 4.5))
    ax = fig.add_subplot()
    x = np.arange(len(policies))
    bottom = np.zeros(len(policies))
    shades = (BLUE_RAMP[1], BLUE_RAMP[3], BLUE_RAMP[5])
    for (metric, label), shade in zip(COMPONENTS, shades, strict=True):
        values = np.nan_to_num([_mean(report, BASE, p, metric) for p in policies])
        ax.bar(
            x,
            values,
            bottom=bottom,
            width=0.6,
            color=shade,
            edgecolor="white",
            linewidth=2,
            label=label,
        )
        bottom += values
    ax.set_xticks(x, [policy_label(p) for p in policies], rotation=20, ha="right")
    ax.set_ylabel("Cost (currency units)")
    ax.set_title("Cost components on the holdout year (mean over replications)")
    style_axes(ax)
    _legend(ax, loc="upper right")
    return _save(fig, out_dir / "cost_components_by_policy.png")


def _store_dots(  # noqa: PLR0917 - one private helper, called twice
    report: Report,
    metric: Callable[[str], str],
    ylabel: str,
    title: str,
    path: Path,
    reference: tuple[float, str] | None,
    bounds: tuple[float, float],
) -> Path | None:
    """Dots per store and policy; intervals are clipped to ``bounds`` (a share's range)."""
    policies = _policies(report)
    stores = list(report.get("stores", []))
    if not policies or not stores:
        return None
    fig = Figure(figsize=(9, 4.5))
    ax = fig.add_subplot()
    x = np.arange(len(stores))
    width = 0.7 / max(len(policies), 1)
    for i, p in enumerate(policies):
        offset = (i - (len(policies) - 1) / 2) * width
        stats = [_stat(report, BASE, p, metric(s)) for s in stores]
        means = [_mean(report, BASE, p, metric(s)) for s in stores]
        errs = np.asarray([_err(s) for s in stats]).T
        if errs.size:
            m = np.asarray(means, dtype=float)
            errs = np.vstack(
                [np.minimum(errs[0], m - bounds[0]), np.minimum(errs[1], bounds[1] - m)]
            ).clip(min=0.0)
        ax.errorbar(
            x + offset,
            means,
            yerr=errs,
            fmt="o",
            markersize=5,
            color=policy_color(p),
            ecolor=policy_color(p),
            elinewidth=1,
            capsize=0,
            label=policy_label(p),
        )
    if reference is not None:
        ax.axhline(reference[0], color=INK_SECONDARY, linewidth=1, linestyle="--")
        ax.annotate(
            reference[1],
            (x[-1] + 0.45, reference[0]),
            xytext=(0, 3),
            textcoords="offset points",
            ha="right",
            fontsize=8,
            color=INK_SECONDARY,
        )
    ax.set_xticks(x, stores)
    ax.set_xlabel("Store")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    style_axes(ax)
    _legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=4)
    return _save(fig, path)


def fill_rate_by_store(report: Report, out_dir: Path) -> Path | None:
    """Fill rate per store and policy, with the allocation floor."""
    floor = report.get("floor")
    return _store_dots(
        report,
        lambda s: f"store.{s}.fill_rate",
        "Fill rate (share of demand sold)",
        f"Fill rate by store on the holdout year ({_subtitle(report)})",
        out_dir / "fill_rate_by_store.png",
        None if floor is None else (float(floor), f"floor {float(floor):.0%}"),
        (0.0, 1.0),
    )


def snap_gap(report: Report, out_dir: Path) -> Path | None:
    """SNAP-day minus non-SNAP-day fill rate per store and policy."""
    return _store_dots(
        report,
        lambda s: f"store.{s}.snap_gap",
        "SNAP minus non-SNAP fill rate (share)",
        "Fill-rate gap on SNAP days by store (0 = no gap)",
        out_dir / "snap_gap.png",
        (0.0, "no gap"),
        (-1.0, 1.0),
    )


def _label_floors(ax: Axes, floors: list[float], xs: list[float], ys: list[float]) -> None:
    """Label each point with its floor; floors that land on one point share a label."""
    points: dict[tuple[float, float], list[float]] = {}
    for f, xv, yv in zip(floors, xs, ys, strict=True):
        if math.isfinite(xv) and math.isfinite(yv):
            points.setdefault((round(xv, 6), round(yv, 3)), []).append(f)
    for (xv, yv), fs in points.items():
        ax.annotate(
            ("floor " if len(fs) == 1 else "floors ") + ", ".join(f"{100 * f:g}%" for f in fs),
            (xv, yv),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
            color=INK_SECONDARY,
        )


def floor_tradeoff(report: Report, out_dir: Path) -> Path | None:
    """Total cost against worst-store fill rate at each floor, per policy."""
    floors = sorted(
        (float(s["label"]), name)
        for name, s in report.get("scenarios", {}).items()
        if s.get("group") == "floor"
    )
    if len(floors) < 2:  # noqa: PLR2004
        return None
    policies = _policies(report, floors[0][1])
    fig = Figure(figsize=(8, 5))
    ax = fig.add_subplot()
    for p in policies:
        xs = [_mean(report, name, p, "worst_store_fill_rate") for _, name in floors]
        ys = [_mean(report, name, p, "total_cost") for _, name in floors]
        ax.plot(
            xs,
            ys,
            color=policy_color(p),
            linewidth=2,
            marker="o",
            markersize=6,
            label=policy_label(p),
        )
        if p == policies[0]:
            _label_floors(ax, [f for f, _ in floors], xs, ys)
    ax.set_xlabel("Worst-store fill rate (share of demand sold)")
    ax.set_ylabel("Total cost (currency units)")
    ax.set_title("Price of the fill-rate floor (holdout year, mean over replications)")
    style_axes(ax, grid_axis="both")
    _legend(ax, loc="best")
    return _save(fig, out_dir / "floor_tradeoff.png")


def segment_heatmap(report: Report, out_dir: Path, policy: str = "ppo") -> Path | None:
    """Cost saving of ``policy`` against each segment's best baseline (category x velocity)."""
    savings: Mapping[str, float | None] = report.get("segment_saving_pct", {}).get(policy, {})
    if not savings:
        return None
    cats = sorted({k.split("/")[0] for k in savings})
    grid = np.full((len(cats), len(VELOCITIES)), np.nan)
    for key, value in savings.items():
        cat, vel = key.split("/")
        if vel in VELOCITIES and value is not None:
            grid[cats.index(cat), VELOCITIES.index(vel)] = value
    finite = grid[np.isfinite(grid)]
    bound = max(float(np.abs(finite).max()) if finite.size else 1.0, 1e-6)
    fig = Figure(figsize=(6.5, 1.2 + 0.7 * len(cats)))
    ax = fig.add_subplot()
    image = ax.imshow(grid, cmap=DIVERGING, norm=TwoSlopeNorm(0.0, -bound, bound), aspect="auto")
    for i in range(len(cats)):
        for j in range(len(VELOCITIES)):
            v = grid[i, j]
            ax.text(
                j,
                i,
                "n/a" if math.isnan(v) else f"{v:+.1f}%",
                ha="center",
                va="center",
                fontsize=9,
                color=INK,
            )
    ax.set_xticks(range(len(VELOCITIES)), list(VELOCITIES))
    ax.set_yticks(range(len(cats)), cats)
    ax.set_xlabel("Velocity segment")
    ax.set_ylabel("Category")
    style_axes(ax, grid_axis="none")
    ax.set_title(
        f"{policy_label(policy)} cost saving vs best baseline per segment\n"
        "(positive = PPO cheaper; n/a = no pairs in segment)",
        fontsize=10,
    )
    bar = fig.colorbar(image, ax=ax)
    bar.outline.set_visible(False)
    bar.set_label("Cost saving (%)", color=INK_SECONDARY)
    bar.ax.tick_params(colors=INK_SECONDARY, labelsize=8)
    return _save(fig, out_dir / "segment_heatmap.png")


def stress_results(report: Report, out_dir: Path, policy: str = "ppo") -> Path | None:
    """Cost saving of ``policy`` against the best baseline in every scenario."""
    rows = []
    for name, s in report.get("scenarios", {}).items():
        saving = s.get("saving_pct", {}).get(policy)
        best = s.get("best_baseline")
        diff = s.get("paired", {}).get(policy, {}).get("total_cost")
        best_cost = _mean(report, name, best, "total_cost") if best else math.nan
        if saving is None or not math.isfinite(best_cost) or best_cost == 0:
            continue
        lo = hi = 0.0
        if diff and diff.get("low") is not None and diff.get("high") is not None:
            # saving = -diff / best_cost; the interval flips.
            lo = saving - (-float(diff["high"]) / best_cost * 100)
            hi = (-float(diff["low"]) / best_cost * 100) - saving
        rows.append((name, float(saving), max(lo, 0.0), max(hi, 0.0)))
    if len(rows) < 2 or not report.get("stress_evaluated"):  # noqa: PLR2004
        return None
    names = [r[0] for r in rows]
    values = np.asarray([r[1] for r in rows])
    errs = np.asarray([[r[2] for r in rows], [r[3] for r in rows]])
    fig = Figure(figsize=(8, 0.9 + 0.28 * len(rows)))
    ax = fig.add_subplot()
    y = np.arange(len(rows))
    ax.barh(
        y,
        values,
        height=0.6,
        color=policy_color(policy),
        edgecolor="white",
        linewidth=1,
        xerr=errs,
        ecolor=INK_SECONDARY,
        capsize=2,
    )
    ax.axvline(0, color=INK_SECONDARY, linewidth=1)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("Cost saving vs best baseline (%; positive = cheaper)")
    ax.set_title(f"{policy_label(policy)} under stress ({_subtitle(report)})")
    style_axes(ax, grid_axis="x")
    return _save(fig, out_dir / "stress_results.png")


def action_histogram(report: Report, out_dir: Path, policy: str = "ppo") -> Path | None:
    """Share of pair-days at each days-of-cover target ``k``."""
    shares = report.get("diagnostics", {}).get(policy, {}).get("action_shares")
    if not shares:
        return None
    fig = Figure(figsize=(8, 4))
    ax = fig.add_subplot()
    k = np.arange(len(shares))
    ax.bar(k, shares, width=0.8, color=policy_color(policy), edgecolor="white", linewidth=1)
    ax.set_xticks(k)
    ax.set_xlabel("Days-of-cover target k (days)")
    ax.set_ylabel("Share of pair-days")
    entropy = report["diagnostics"][policy].get("entropy_bits")
    extra = "" if entropy is None else f", entropy {float(entropy):.2f} bits"
    ax.set_title(f"{policy_label(policy)} actions on the holdout year{extra}")
    style_axes(ax)
    return _save(fig, out_dir / "action_histogram.png")


def feature_importance(report: Report, out_dir: Path) -> Path | None:
    """Top permutation importances of PPO's days-of-cover choice."""
    rows: Sequence[Mapping[str, Any]] = report.get("feature_importance", [])
    if not rows:
        return None
    names = [str(r["feature"]) for r in rows]
    values = np.asarray([float(r["mean_abs_change"]) for r in rows])
    errs = np.asarray([float(r.get("std_abs_change", 0.0)) for r in rows])
    fig = Figure(figsize=(8, 0.9 + 0.3 * len(rows)))
    ax = fig.add_subplot()
    y = np.arange(len(rows))
    ax.barh(
        y, values, height=0.6, color=policy_color("ppo"), xerr=errs, ecolor=INK_SECONDARY, capsize=2
    )
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("Mean change in chosen k when shuffled (days of cover)")
    ax.set_title("Permutation importance of the observation features (PPO)")
    style_axes(ax, grid_axis="x")
    return _save(fig, out_dir / "feature_importance.png")


FIGURES: tuple[Callable[[Report, Path], Path | None], ...] = (
    cost_by_policy,
    cost_components_by_policy,
    fill_rate_by_store,
    floor_tradeoff,
    snap_gap,
    segment_heatmap,
    stress_results,
    action_histogram,
    feature_importance,
)


def write_figures(report: Report, out_dir: Path) -> dict[str, Path]:
    """Every figure the report supports; returns name -> path."""
    out: dict[str, Path] = {}
    for draw in FIGURES:
        path = draw(report, out_dir)
        if path is None:
            logger.info("skipped %s: no data in the report", draw.__name__)
        else:
            out[path.stem] = path
    return out
