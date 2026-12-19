"""Shock detector switching on and off, and the guarded policy."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from rl_inventory.config import ShockDetectionConfig
from rl_inventory.evaluation.shock import GuardedPolicy, ShockDetector, forecast_interval
from rl_inventory.policies.base import IntArray, ObsArray, PolicyContext

SETTINGS = ShockDetectionConfig(interval=0.8, trigger_days=3, recovery_days=2, stale_after_days=1)


def _detector(lifted: list[set[str]], restored: list[set[str]]) -> ShockDetector:
    return ShockDetector(
        SETTINGS,
        np.array(["S1", "S1", "S2"]),
        np.array(["a", "b", "a"]),
        np.array(["W1", "W1", "W2"]),
        on_lift=lifted.append,
        on_restore=restored.append,
    )


def test_n_consecutive_days_outside_trigger_fallback(caplog: pytest.LogCaptureFixture) -> None:
    lifted: list[set[str]] = []
    restored: list[set[str]] = []
    det = _detector(lifted, restored)
    caplog.set_level(logging.INFO, logger="rl_inventory.evaluation.shock")
    det.observe([True, False, False], 0)
    det.observe([True, True, False], 1)
    assert not det.active.any()
    det.observe([True, True, False], 2)
    assert det.active.tolist() == [True, False, False]
    assert lifted == [{"W1"}]
    assert det.events[-1].to_fallback
    assert det.events[-1].reason == "shock"
    assert det.events[-1].day == 2
    assert "fallback for S1/a (shock)" in caplog.text


def test_a_normal_day_resets_the_trigger_count() -> None:
    det = _detector([], [])
    for day, outside in enumerate([True, True, False, True, True]):
        det.observe([outside, False, False], day)
    assert not det.active.any()
    assert det.events == []


def test_m_normal_days_switch_back_and_restore_the_cap() -> None:
    lifted: list[set[str]] = []
    restored: list[set[str]] = []
    det = _detector(lifted, restored)
    for day in range(3):
        det.observe([True, True, False], day)
    assert det.active.tolist() == [True, True, False]
    # pair 0 recovers, pair 1 stays outside: W1 keeps its lifted cap
    det.observe([False, True, False], 3)
    det.observe([False, True, False], 4)
    assert det.active.tolist() == [False, True, False]
    assert restored == []
    det.observe([False, False, False], 5)
    det.observe([False, False, False], 6)
    assert not det.active.any()
    assert restored == [{"W1"}]
    switches = [(e.day, e.pair, e.to_fallback) for e in det.events]
    assert switches == [(2, 0, True), (2, 1, True), (4, 0, False), (6, 1, False)]


def test_missing_inputs_switch_at_once_and_recover() -> None:
    lifted: list[set[str]] = []
    restored: list[set[str]] = []
    det = _detector(lifted, restored)
    det.check_inputs([False, False, True], 0)
    assert det.active.tolist() == [False, False, True]
    assert det.events[-1].reason == "inputs"
    # outside-interval days while inputs are bad do not count towards a shock
    det.observe([False, False, True], 0)
    det.check_inputs([False, False, False], 1)
    det.observe([False, False, False], 1)
    assert det.active[2]
    det.check_inputs([False, False, False], 2)
    det.observe([False, False, False], 2)
    assert not det.active[2]
    assert lifted == []
    assert restored == []
    assert det.events[-1].reason == "inputs"
    assert not det.events[-1].to_fallback


def test_shock_during_input_fallback_takes_over_without_a_second_switch() -> None:
    lifted: list[set[str]] = []
    det = _detector(lifted, [])
    det.check_inputs([True, False, False], 0)
    det.check_inputs([False, False, False], 1)
    for day in range(1, 4):
        det.observe([True, False, False], day)
    assert det.reason[0] == "shock"
    assert lifted == [{"W1"}]
    assert [e.reason for e in det.events if e.to_fallback] == ["inputs"]


def test_forecast_interval_brackets_the_mean() -> None:
    low, high = forecast_interval([5.0, 0.0, np.nan], [0.5, 0.5, 0.5], 0.8)
    assert low[0] < 5 < high[0]
    assert low[1] == high[1] == 0
    assert high[2] == 0
    wide_low, wide_high = forecast_interval([5.0], [0.5], 0.98)
    assert wide_low[0] <= low[0]
    assert wide_high[0] >= high[0]


class _Constant:
    """Orders a fixed quantity; records ``k`` like a learned policy."""

    def __init__(self, units: int, *, uses_observation: bool) -> None:
        self.units = units
        self.uses_observation = uses_observation
        self.last_actions: IntArray | None = None
        self.seen: list[ObsArray | None] = []

    def act(self, observation: ObsArray | None, context: PolicyContext) -> IntArray:
        self.seen.append(observation)
        self.last_actions = np.full(context.n_slots, 7, dtype=np.int64)
        return np.full(context.n_slots, self.units, dtype=np.int64)


def _context(day: int, mean: list[float]) -> PolicyContext:
    n = len(mean)
    m = np.asarray(mean, dtype=float)
    return PolicyContext(
        day=day,
        inventory_position=np.zeros(n, dtype=np.int64),
        forecast_mean=m,
        forecast_window=np.repeat(m[:, None], 3, axis=1),
        dispersion_window=np.full((n, 3), 0.2),
        mu=np.full(n, 5.0),
        holding=np.full(n, 0.1),
        lost_sale=np.full(n, 1.0),
        fixed_order=1.0,
        lead_time_days=2,
        max_days_of_cover=21,
    )


def test_guarded_policy_switches_per_pair() -> None:
    primary = _Constant(10, uses_observation=True)
    fallback = _Constant(3, uses_observation=False)
    det = _detector([], [])
    policy = GuardedPolicy(primary, fallback, det)
    assert policy.uses_observation
    obs = np.ones((3, 4), dtype=np.float32)
    obs[1, 2] = np.nan
    out = policy.act(obs, _context(0, [5.0, 5.0, 5.0]))
    assert out.tolist() == [10, 3, 10]
    assert policy.last_fallback.tolist() == [False, True, False]
    assert policy.last_actions is not None
    seen = primary.seen[-1]
    assert seen is not None
    assert np.isfinite(seen).all()
    for day in range(1, 4):
        policy.act(np.ones((3, 4), dtype=np.float32), _context(day, [5.0, 5.0, 5.0]))
        policy.observe_demand([500, 5, 5])
    assert det.active.tolist() == [True, False, False]
    out = policy.act(None, _context(4, [5.0, 5.0, np.nan]))
    assert out.tolist() == [3, 10, 3]


def test_guarded_policy_stale_inputs_and_no_bounds() -> None:
    det = _detector([], [])
    policy = GuardedPolicy(
        _Constant(10, uses_observation=False),
        _Constant(3, uses_observation=False),
        det,
        input_age_days=[0, 2, 1],
    )
    policy.observe_demand([1, 1, 1])  # before the first act: ignored
    assert det.events == []
    out = policy.act(None, _context(0, [5.0, 5.0, 5.0]))
    assert out.tolist() == [10, 3, 10]
