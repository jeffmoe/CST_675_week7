"""Tests for episodes, domain randomization and shocks (rl_inventory.env.scenario)."""

from __future__ import annotations

import numpy as np
import pytest

from fixtures import engine_factory as ef
from fixtures.panel_factory import FIRST_DATE, TRAIN_END, split_overrides, synthetic_paths
from rl_inventory.env.panel import PairPanel, panel_from_paths
from rl_inventory.env.scenario import (
    EpisodeParams,
    ScenarioError,
    Shock,
    base_params,
    draw_params,
    draw_scenario,
    draw_shock,
    valid_starts,
)


@pytest.fixture
def panel() -> PairPanel:
    return panel_from_paths(synthetic_paths(n_pairs=3), FIRST_DATE, TRAIN_END)


def test_start_leaves_history_and_stays_in_training(panel: PairPanel) -> None:
    cfg = ef.config(*split_overrides())
    train_end = panel.day_index(TRAIN_END)
    for seed in range(30):
        sc = draw_scenario(panel, cfg, np.random.default_rng(seed))
        assert sc.start >= 28
        assert sc.start + sc.length - 1 <= train_end
        assert sc.length == 365


def test_valid_starts_skip_days_without_a_forecast(panel: PairPanel) -> None:
    panel.forecast_mean[1, 50] = np.nan
    starts = valid_starts(panel, (FIRST_DATE, TRAIN_END), 30, 28)
    # A start s uses columns s - 28 .. s + 29; none of them may be column 50.
    assert starts.min() == 51 + 28
    assert not ((starts - 28 <= 50) & (starts + 30 > 50)).any()
    assert starts.max() == panel.day_index(TRAIN_END) - 30 + 1


def test_no_room_is_an_error(panel: PairPanel) -> None:
    cfg = ef.config(*split_overrides(), "env.episode_length=420")
    with pytest.raises(ScenarioError, match="no 420-day episode"):
        draw_scenario(panel, cfg, np.random.default_rng(0))


def test_fixed_start_and_length(panel: PairPanel) -> None:
    cfg = ef.config(*split_overrides())
    sc = draw_scenario(panel, cfg, np.random.default_rng(0), start=100, length=10, shocks=False)
    assert (sc.start, sc.length, sc.shock) == (100, 10, None)
    assert sc.demand_multipliers().tolist() == [1.0] * 10


def test_randomized_params_stay_in_range() -> None:
    cfg = ef.config()
    r = cfg.env.randomization
    rng = np.random.default_rng(4)
    draws = [draw_params(cfg, rng) for _ in range(500)]
    for name in (
        "late_rate",
        "warehouse_fill_rate",
        "demand_noise",
        "holding_rate",
        "gross_margin",
    ):
        values = np.array([getattr(p, name) for p in draws])
        lo, hi = getattr(r, name)
        assert values.min() >= lo
        assert values.max() <= hi
        assert values.max() - values.min() > 0.5 * (hi - lo)
    assert {p.beta for p in draws} == {0.0, 0.5, 1.0}
    assert {p.late_delay_max_days for p in draws} == {1, 2, 3}
    assert all(p.late_delay_min_days == 1 for p in draws)


def test_base_params_match_config() -> None:
    p = base_params(ef.config())
    assert (p.base_lead_days, p.late_rate, p.warehouse_fill_rate) == (2, 0.10, 0.95)
    assert (p.holding_rate, p.gross_margin, p.beta, p.demand_noise) == (0.25, 0.24, 0.5, 1.0)


def test_randomization_switch(panel: PairPanel) -> None:
    cfg = ef.config(*split_overrides(), "env.randomization.enabled=false")
    sc = draw_scenario(panel, cfg, np.random.default_rng(0))
    assert sc.params == base_params(cfg)
    forced = draw_scenario(panel, cfg, np.random.default_rng(0), randomize=True)
    assert forced.params != base_params(cfg)


def test_lead_time_moments() -> None:
    p = EpisodeParams(2, 0.1, 1, 2, 1.0, 1.0, 0.25, 0.24, 0.5)
    assert p.lead_time_mean == pytest.approx(2 + 0.1 * 1.5)
    # E[d^2] = 0.1 * 2.5, E[d] = 0.15 -> var = 0.25 - 0.0225
    assert p.lead_time_std == pytest.approx(np.sqrt(0.2275))
    assert EpisodeParams(2, 0.0, 1, 2, 1.0, 1.0, 0.25, 0.24, 0.5).lead_time_std == 0.0


def test_shocks_follow_the_config() -> None:
    shocks = ef.config("env.shocks.probability=1.0").env.shocks
    rng = np.random.default_rng(8)
    drawn = [draw_shock(shocks, 365, rng) for _ in range(400)]
    assert all(s is not None for s in drawn)
    kinds = [s.kind for s in drawn if s is not None]
    assert 0.4 < kinds.count("jump") / len(kinds) < 0.6
    for s in drawn:
        assert s is not None
        lo, hi = shocks.jump_multiplier if s.kind == "jump" else shocks.drop_multiplier
        assert lo <= s.multiplier <= hi
        assert 7 <= s.length <= 28
        assert 0 <= s.start <= 365 - s.length
    none = ef.config("env.shocks.probability=0.0").env.shocks
    assert draw_shock(none, 365, rng) is None


def test_shock_multipliers_and_short_episodes() -> None:
    m = Shock(kind="drop", start=2, length=3, multiplier=0.5).multipliers(7)
    assert m.tolist() == [1, 1, 0.5, 0.5, 0.5, 1, 1]
    shocks = ef.config("env.shocks.probability=1.0").env.shocks
    short = draw_shock(shocks, 5, np.random.default_rng(0))
    assert short is not None
    assert short.length <= 5


def test_shock_share_matches_probability(panel: PairPanel) -> None:
    cfg = ef.config(*split_overrides(), "env.episode_length=60")
    rng = np.random.default_rng(1)
    shocked = [draw_scenario(panel, cfg, rng).shock is not None for _ in range(1000)]
    assert np.mean(shocked) == pytest.approx(0.2, abs=0.04)


def test_scenarios_are_reproducible(panel: PairPanel) -> None:
    cfg = ef.config(*split_overrides())
    a = draw_scenario(panel, cfg, np.random.default_rng(3))
    b = draw_scenario(panel, cfg, np.random.default_rng(3))
    c = draw_scenario(panel, cfg, np.random.default_rng(4))
    assert a == b
    assert a != c
