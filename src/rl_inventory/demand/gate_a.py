"""Gate A: does simulated demand match the held-out year? (plan Section 8).

Before any policy is trained, demand simulated from the fitted model has to reproduce
the held-out de-censored demand closely enough to be trusted. Three checks run on the
holdout window, each with a threshold from ``demand.gate_a``:

* **Weekly totals by category.** For each complete 7-day block from the holdout start,
  the simulator's expected category total (the mean over simulated paths) is compared
  with the actual total. The check value is the largest per-category MAPE.
* **Daily distribution per velocity segment.** The two-sample Kolmogorov-Smirnov
  statistic between pooled simulated daily demand and actual daily demand (rounded to
  whole units, since the simulator draws counts). The check value is the largest
  per-segment statistic.
* **SNAP-day uplift.** ``mean(demand on SNAP days) / mean(other days) - 1``, actual vs
  simulated, for the categories in ``snap_categories``. The check value is the largest
  absolute difference.

Paths are drawn one at a time and reduced to histograms and totals, so memory stays
proportional to the number of holdout rows, not rows times paths.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from rl_inventory.config import GateAConfig, SplitConfig
from rl_inventory.data.split import window_mask
from rl_inventory.demand.forecast import TARGET, sample_demand

logger = logging.getLogger(__name__)

WEEK_DAYS = 7
GATE_COLUMNS = ("cat_id", "segment", "date", "snap", TARGET, "forecast_mean", "dispersion")


class GateAError(ValueError):
    """Raised when the holdout data cannot be evaluated."""


@dataclass(frozen=True)
class GateAResult:
    """Outcome of Gate A.

    Attributes:
        passed: Whether every evaluated check passed.
        checks: Per-check value, threshold, pass flag and breakdown.
        info: Context (window, row counts, seed, number of paths).
    """

    passed: bool
    checks: dict[str, dict[str, Any]]
    info: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form for ``gate_a.json``."""
        return {"passed": self.passed, **self.info, "checks": self.checks}


def ks_from_counts(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> float:
    """Two-sample KS statistic from histograms of integer values on the same bins."""
    if a.sum() == 0 or b.sum() == 0:
        return float("nan")
    size = max(len(a), len(b))
    a = np.pad(a, (0, size - len(a)))
    b = np.pad(b, (0, size - len(b)))
    cdf_a = np.cumsum(a) / a.sum()
    cdf_b = np.cumsum(b) / b.sum()
    return float(np.max(np.abs(cdf_a - cdf_b)))


def ks_statistic(a: npt.ArrayLike, b: npt.ArrayLike) -> float:
    """Two-sample KS statistic of two samples of non-negative integers."""
    x = np.asarray(a, dtype=np.int64)
    y = np.asarray(b, dtype=np.int64)
    size = int(max(np.max(x, initial=0), np.max(y, initial=0))) + 1
    return ks_from_counts(
        np.bincount(x, minlength=size).astype(np.float64),
        np.bincount(y, minlength=size).astype(np.float64),
    )


def snap_uplift(values: npt.NDArray[np.float64], snap: npt.NDArray[np.bool_]) -> float | None:
    """``mean(values on SNAP days) / mean(values on other days) - 1``; None if undefined."""
    if not snap.any() or snap.all():
        return None
    base = float(values[~snap].mean())
    if base <= 0:
        return None
    return float(values[snap].mean()) / base - 1.0


def mape(actual: npt.NDArray[np.float64], predicted: npt.NDArray[np.float64]) -> float | None:
    """Mean absolute percentage error over entries with positive ``actual``."""
    ok = actual > 0
    if not ok.any():
        return None
    return float(np.mean(np.abs(predicted[ok] - actual[ok]) / actual[ok]))


def holdout_rows(paths: pd.DataFrame, split: SplitConfig) -> pd.DataFrame:
    """Rows of the demand-path table inside the holdout window, with a target value.

    Raises:
        GateAError: If columns are missing or the window has no rows.
    """
    missing = [c for c in GATE_COLUMNS if c not in paths.columns]
    if missing:
        msg = f"Gate A needs columns {missing} in the demand paths"
        raise GateAError(msg)
    mask = window_mask(paths["date"], split.holdout_start, split.holdout_end)
    rows: pd.DataFrame = paths.loc[mask & paths[TARGET].notna()].reset_index(drop=True)
    if rows.empty:
        msg = "no holdout rows in the demand paths; check data.split"
        raise GateAError(msg)
    return rows


def _check(value: float | None, threshold: float, detail: dict[str, Any]) -> dict[str, Any]:
    evaluated = value is not None and not np.isnan(value)
    return {
        "value": value if evaluated else None,
        "threshold": threshold,
        "evaluated": evaluated,
        "passed": bool(evaluated and value is not None and value <= threshold),
        **detail,
    }


@dataclass(frozen=True)
class _Layout:
    """Integer codes that group holdout rows by category, segment and week."""

    cat_names: list[str]
    seg_names: list[str]
    cat_code: npt.NDArray[np.int64]
    seg_code: npt.NDArray[np.int64]
    snap: npt.NDArray[np.bool_]
    n_weeks: int
    in_week: npt.NDArray[np.bool_]
    cell: npt.NDArray[np.int64]
    n_cells: int

    @classmethod
    def of(cls, holdout: pd.DataFrame, holdout_start: pd.Timestamp) -> _Layout:
        cats = holdout["cat_id"].astype(str).to_numpy()
        segments = holdout["segment"].astype(str).to_numpy()
        day = (holdout["date"] - holdout_start).dt.days.to_numpy(dtype=np.int64)
        n_weeks = int((day.max() + 1) // WEEK_DAYS)
        week = np.where(day < n_weeks * WEEK_DAYS, day // WEEK_DAYS, -1)
        cat_names = sorted(set(cats))
        seg_names = sorted(set(segments))
        cat_code = np.searchsorted(cat_names, cats).astype(np.int64)
        in_week = week >= 0
        stride = max(n_weeks, 1)
        return cls(
            cat_names=cat_names,
            seg_names=seg_names,
            cat_code=cat_code,
            seg_code=np.searchsorted(seg_names, segments).astype(np.int64),
            snap=holdout["snap"].to_numpy(dtype=np.int64) == 1,
            n_weeks=n_weeks,
            in_week=in_week,
            cell=cat_code[in_week] * stride + week[in_week],
            n_cells=len(cat_names) * stride,
        )


@dataclass
class _Simulated:
    """Reductions of the simulated paths: weekly totals, SNAP sums and histograms."""

    week_total: npt.NDArray[np.float64]
    snap_sum: npt.NDArray[np.float64]
    hist: list[npt.NDArray[np.float64]]


def _simulate(
    mean: npt.NDArray[np.float64],
    alpha: npt.NDArray[np.float64],
    layout: _Layout,
    n_paths: int,
    rng: np.random.Generator,
) -> _Simulated:
    sim = _Simulated(
        week_total=np.zeros(layout.n_cells),
        snap_sum=np.zeros((len(layout.cat_names), 2)),
        hist=[np.zeros(1) for _ in layout.seg_names],
    )
    for _ in range(n_paths):
        draw = sample_demand(mean, alpha, rng)
        sim.week_total += np.bincount(
            layout.cell, weights=draw[layout.in_week], minlength=layout.n_cells
        )
        for code in range(len(layout.cat_names)):
            sel = layout.cat_code == code
            sim.snap_sum[code, 0] += draw[sel & ~layout.snap].sum()
            sim.snap_sum[code, 1] += draw[sel & layout.snap].sum()
        for code in range(len(layout.seg_names)):
            counts = np.bincount(draw[layout.seg_code == code])
            size = max(len(counts), len(sim.hist[code]))
            sim.hist[code] = np.pad(sim.hist[code], (0, size - len(sim.hist[code])))
            sim.hist[code][: len(counts)] += counts
    sim.week_total /= n_paths
    return sim


def _weekly_check(
    actual: npt.NDArray[np.float64], layout: _Layout, sim: _Simulated, gate: GateAConfig
) -> dict[str, Any]:
    act_week = np.bincount(layout.cell, weights=actual[layout.in_week], minlength=layout.n_cells)
    n = layout.n_weeks
    weekly = {
        cat: mape(act_week[code * n : (code + 1) * n], sim.week_total[code * n : (code + 1) * n])
        for code, cat in enumerate(layout.cat_names)
    }
    values = [v for v in weekly.values() if v is not None]
    return _check(
        max(values) if values else None,
        gate.weekly_mape_max,
        {"n_weeks": n, "by_cat_id": weekly},
    )


def _ks_check(
    actual: npt.NDArray[np.float64], layout: _Layout, sim: _Simulated, gate: GateAConfig
) -> dict[str, Any]:
    actual_int = np.rint(actual).astype(np.int64)
    ks: dict[str, float | None] = {}
    for code, seg in enumerate(layout.seg_names):
        act_hist = np.bincount(actual_int[layout.seg_code == code]).astype(np.float64)
        value = ks_from_counts(act_hist, sim.hist[code])
        ks[seg] = None if np.isnan(value) else value
    values = [v for v in ks.values() if v is not None]
    return _check(max(values) if values else None, gate.ks_max, {"by_segment": ks})


def _snap_check(
    actual: npt.NDArray[np.float64], layout: _Layout, sim: _Simulated, gate: GateAConfig
) -> dict[str, Any]:
    uplift: dict[str, Any] = {}
    gated: list[float] = []
    snap = layout.snap
    for code, cat in enumerate(layout.cat_names):
        sel = layout.cat_code == code
        act_up = snap_uplift(actual[sel], snap[sel])
        n_snap, n_other = int((sel & snap).sum()), int((sel & ~snap).sum())
        sim_up = None
        if n_snap and n_other and sim.snap_sum[code, 0] > 0:
            sim_up = float(sim.snap_sum[code, 1] / n_snap / (sim.snap_sum[code, 0] / n_other)) - 1.0
        diff = None if act_up is None or sim_up is None else abs(act_up - sim_up)
        is_gated = cat in gate.snap_categories
        uplift[cat] = {"actual": act_up, "simulated": sim_up, "abs_diff": diff, "gated": is_gated}
        if is_gated and diff is not None:
            gated.append(diff)
    return _check(
        max(gated) if gated else None,
        gate.snap_uplift_abs_diff_max,
        {"categories": list(gate.snap_categories), "by_cat_id": uplift},
    )


REQUIRED_CHECKS = ("weekly_mape", "daily_ks")
"""Checks that must be evaluated (and pass) for the gate to pass."""


def evaluate_gate_a(
    holdout: pd.DataFrame,
    gate: GateAConfig,
    holdout_start: pd.Timestamp,
    rng: np.random.Generator,
) -> GateAResult:
    """Simulate holdout demand from the model and compare it with the actual year.

    Args:
        holdout: Holdout rows (see :func:`holdout_rows`): ``cat_id``, ``segment``,
            ``date``, ``snap``, ``demand_decensored``, ``forecast_mean`` and ``dispersion``.
        gate: Number of paths, thresholds and gated SNAP categories.
        holdout_start: First day of the window; weeks are counted from it.
        rng: Seeded generator for the simulated paths.

    Returns:
        The result. ``passed`` needs the weekly and distribution checks to be evaluated
        and every evaluated check to pass; the SNAP check is skipped when no gated
        category has both SNAP and other days.
    """
    actual = holdout[TARGET].to_numpy(dtype=np.float64)
    layout = _Layout.of(holdout, holdout_start)
    sim = _simulate(
        holdout["forecast_mean"].to_numpy(dtype=np.float64),
        holdout["dispersion"].to_numpy(dtype=np.float64),
        layout,
        gate.n_paths,
        rng,
    )
    checks = {
        "weekly_mape": _weekly_check(actual, layout, sim, gate),
        "daily_ks": _ks_check(actual, layout, sim, gate),
        "snap_uplift": _snap_check(actual, layout, sim, gate),
    }
    passed = all(checks[name]["passed"] for name in REQUIRED_CHECKS) and all(
        c["passed"] for c in checks.values() if c["evaluated"]
    )
    info = {
        "n_paths": gate.n_paths,
        "rows": len(holdout),
        "holdout_start": holdout_start.date().isoformat(),
        "holdout_end": holdout["date"].max().date().isoformat(),
    }
    for name, check in checks.items():
        status = "pass" if check["passed"] else "FAIL" if check["evaluated"] else "not evaluated"
        value = "n/a" if check["value"] is None else f"{check['value']:.4f}"
        logger.info("Gate A %s: %s (threshold %g) -> %s", name, value, check["threshold"], status)
    logger.info("Gate A %s", "PASSED" if passed else "FAILED")
    return GateAResult(passed=passed, checks=checks, info=info)
