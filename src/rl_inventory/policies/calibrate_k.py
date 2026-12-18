"""Calibrate the fixed order cost K (plan Section 2.7).

K has no public value, so it is set so that a tuned (s,S) policy orders about
``costs.fixed_order_cost_target_orders_per_week`` times a week (2) for the
median-velocity item. Order frequency falls as K rises, so K is found by bisection on a
log scale inside ``baselines.calibration.k_bounds``. Every step re-tunes (s,S) for the
item's store pairs at that K, with the same common random numbers.

The result goes to ``baselines.calibrated_path`` (``configs/calibrated.yaml``), which
``rl-inventory baselines tune`` reads when ``costs.fixed_order_cost`` is null. Stress
runs use ``costs.fixed_order_cost_stress_multipliers`` (0.5 K and 2 K).
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import yaml

from rl_inventory.config import Config
from rl_inventory.env.panel import PairPanel
from rl_inventory.policies.tuning import (
    CommonRandomNumbers,
    TuningError,
    config_hash,
    draw_common_numbers,
    tune_policy,
)

__all__ = [
    "BisectionResult",
    "CalibrationError",
    "CalibrationResult",
    "TuningError",
    "bisect_k",
    "calibrate_k",
    "median_velocity_item",
    "read_calibrated_k",
    "write_calibrated",
]

logger = logging.getLogger(__name__)


class CalibrationError(ValueError):
    """Raised when the calibrated file is missing or malformed."""


@dataclasses.dataclass(frozen=True)
class BisectionResult:
    """Outcome of :func:`bisect_k`.

    Attributes:
        k: The calibrated value.
        value: The function's value at ``k``.
        iterations: Bisection steps taken (the two bound checks not counted).
        converged: Whether ``|value - target| <= tolerance``.
        history: Every ``(k, value)`` evaluated, in order.
    """

    k: float
    value: float
    iterations: int
    converged: bool
    history: tuple[tuple[float, float], ...]


def bisect_k(
    frequency: Callable[[float], float],
    *,
    target: float,
    tolerance: float,
    bounds: tuple[float, float],
    max_iterations: int,
) -> BisectionResult:
    """Find ``k`` with ``frequency(k)`` within ``tolerance`` of ``target``.

    ``frequency`` must be non-increasing in ``k``. Midpoints are geometric, since K may
    span orders of magnitude. If the target lies outside the bounds' values, the nearer
    bound is returned with ``converged=False``.
    """
    lo, hi = bounds
    history: list[tuple[float, float]] = []

    def evaluate(k: float) -> float:
        value = frequency(k)
        history.append((k, value))
        logger.info("K = %.4f: %.3f orders per week", k, value)
        return value

    f_lo = evaluate(lo)
    if f_lo <= target + tolerance:
        return BisectionResult(lo, f_lo, 0, abs(f_lo - target) <= tolerance, tuple(history))
    f_hi = evaluate(hi)
    if f_hi >= target - tolerance:
        return BisectionResult(hi, f_hi, 0, abs(f_hi - target) <= tolerance, tuple(history))
    best_k, best_f = (lo, f_lo) if abs(f_lo - target) < abs(f_hi - target) else (hi, f_hi)
    for step in range(1, max_iterations + 1):
        mid = math.sqrt(lo * hi)
        f_mid = evaluate(mid)
        if abs(f_mid - target) < abs(best_f - target):
            best_k, best_f = mid, f_mid
        if abs(f_mid - target) <= tolerance:
            return BisectionResult(mid, f_mid, step, True, tuple(history))
        if f_mid > target:
            lo = mid
        else:
            hi = mid
    return BisectionResult(best_k, best_f, max_iterations, False, tuple(history))


def median_velocity_item(panel: PairPanel) -> str:
    """The item whose mean ``mu`` across its stores is the (lower) median of all items."""
    items = np.unique(panel.item_id)
    velocity = np.asarray([panel.mu[panel.item_id == item].mean() for item in items])
    order = np.argsort(velocity, kind="stable")
    return str(items[order[(len(items) - 1) // 2]])


@dataclasses.dataclass(frozen=True)
class CalibrationResult:
    """The calibrated K and how it was found.

    Attributes:
        fixed_order_cost: K.
        orders_per_week: Mean orders per week of the tuned (s,S) at K.
        iterations: Bisection steps.
        converged: Whether the frequency is within tolerance of the target.
        item_id: The median-velocity item.
        n_pairs: Its store pairs.
        target: Target orders per week.
        config_hash: Hash of the config (with K unset) and the panel.
    """

    fixed_order_cost: float
    orders_per_week: float
    iterations: int
    converged: bool
    item_id: str
    n_pairs: int
    target: float
    config_hash: str


def _with_k(config: Config, k: float | None) -> Config:
    costs = config.costs.model_copy(update={"fixed_order_cost": k})
    return config.model_copy(update={"costs": costs})


def ss_order_frequency(
    panel: PairPanel, config: Config, crn: CommonRandomNumbers, *, n_jobs: int | None = None
) -> Callable[[float], float]:
    """Mean orders per week of (s,S) re-tuned at each K, for every pair of ``panel``."""

    def frequency(k: float) -> float:
        table = tune_policy(panel, _with_k(config, k), "ss", crn, n_jobs=n_jobs)
        return float(table["orders_per_week"].mean())

    return frequency


def calibrate_k(
    panel: PairPanel, config: Config, *, n_jobs: int | None = None
) -> CalibrationResult:
    """Bisect K for the median-velocity item of ``panel``.

    Raises:
        TuningError: If no training year fits.
    """
    uncalibrated = _with_k(config, None)
    item = median_velocity_item(panel)
    sub = panel.select(panel.item_id == item)
    t, cal = config.baselines.tuning, config.baselines.calibration
    crn = draw_common_numbers(
        sub, config, n_years=t.n_years, horizon_days=t.horizon_days, seed=config.seed
    )
    target = config.costs.fixed_order_cost_target_orders_per_week
    logger.info(
        "calibrating K on item %s (%d stores): target %.2f +/- %.2f orders/week",
        item,
        sub.n_pairs,
        target,
        cal.tolerance_orders_per_week,
    )
    result = bisect_k(
        ss_order_frequency(sub, config, crn, n_jobs=n_jobs),
        target=target,
        tolerance=cal.tolerance_orders_per_week,
        bounds=cal.k_bounds,
        max_iterations=cal.max_iterations,
    )
    out = CalibrationResult(
        fixed_order_cost=result.k,
        orders_per_week=result.value,
        iterations=result.iterations,
        converged=result.converged,
        item_id=item,
        n_pairs=sub.n_pairs,
        target=target,
        config_hash=config_hash(uncalibrated, panel),
    )
    log = logger.info if out.converged else logger.warning
    log(
        "K = %.4f after %d iteration(s): %.3f orders/week (target %.2f)%s",
        out.fixed_order_cost,
        out.iterations,
        out.orders_per_week,
        target,
        "" if out.converged else "; not within tolerance",
    )
    return out


def write_calibrated(path: Path, result: CalibrationResult, config: Config) -> None:
    """Write ``costs.fixed_order_cost`` to ``path``, with how it was found as comments."""
    k = result.fixed_order_cost
    stress = ", ".join(
        f"{m:g} K = {m * k:.4f}" for m in config.costs.fixed_order_cost_stress_multipliers
    )
    lines = [
        "# Written by `rl-inventory baselines calibrate-k`. Merge with --config, or leave",
        "# costs.fixed_order_cost null and `baselines tune` reads it from here.",
        f"# config_hash: {result.config_hash}",
        f"# median-velocity item: {result.item_id} ({result.n_pairs} stores)",
        f"# tuned (s,S) orders per week: {result.orders_per_week:.4f} "
        f"(target {result.target:g}, converged: {str(result.converged).lower()})",
        f"# bisection iterations: {result.iterations}",
        f"# stress runs: {stress}",
        "costs:",
        f"  fixed_order_cost: {k:.6g}",
        "",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    logger.info("wrote K = %.6g to %s", k, path)


def read_calibrated_k(path: Path) -> float:
    """``costs.fixed_order_cost`` from a calibrated file.

    Raises:
        CalibrationError: If the file has no positive K.
    """
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    k = data.get("costs", {}).get("fixed_order_cost") if isinstance(data, dict) else None
    if not isinstance(k, (int, float)) or k < 0:
        msg = f"{path} has no non-negative costs.fixed_order_cost"
        raise CalibrationError(msg)
    return float(k)
