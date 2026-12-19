"""The scenario list, applying overrides, dedupe keys and the transit slots."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from fixtures import engine_factory as ef
from rl_inventory.evaluation import stress as st


def _config():  # type: ignore[no-untyped-def]
    return ef.config("costs.fixed_order_cost=2.0")


def test_plan_without_and_with_stress() -> None:
    config = _config()
    short = st.scenario_plan(config, stress=False)
    assert [s.name for s in short] == ["base", "floor=0.9", "floor=0.925", "floor=0.95"]
    full = st.scenario_plan(config, stress=True)
    names = [s.name for s in full]
    for expected in (
        "holding_rate=0.15",
        "holding_rate=0.4",
        "gross_margin=0.14",
        "gross_margin=0.34",
        "goodwill_beta=0",
        "goodwill_beta=0.5",
        "goodwill_beta=1",
        "fixed_order_cost=x0.5",
        "fixed_order_cost=x2",
        "late_rate=0.05",
        "late_rate=0.2",
        "base_lead_days=1",
        "base_lead_days=4",
        "warehouse=0.85",
        "warehouse=0.9",
        "warehouse=0.95",
        "warehouse=1",
        "smoothing_cap=0.15",
        "smoothing_cap=0.4",
        "smoothing_cap=none",
        "shocks=on",
        "shocks=off",
        "h4=warehouse+shocks",
    ):
        assert expected in names
    assert len(set(names)) == len(names)


def test_apply_overrides() -> None:
    config = _config()
    plan = {s.name: s for s in st.scenario_plan(config, stress=True)}
    assert plan["fixed_order_cost=x2"].apply(config).costs.fixed_order_cost == pytest.approx(4.0)
    assert not plan["smoothing_cap=none"].apply(config).env.smoothing.enabled
    lead4 = plan["base_lead_days=4"].apply(config)
    assert lead4.env.lead_time.base_days == 4
    assert lead4.env.transit_slots >= 4 + lead4.env.lead_time.late_delay_max_days
    h4 = plan["h4=warehouse+shocks"]
    assert h4.shocks
    assert h4.apply(config).env.warehouse.fill_rate == pytest.approx(0.85)
    assert h4.apply(config).env.shocks.probability == pytest.approx(1.0)


def test_keys_identify_equal_settings() -> None:
    config = _config()
    plan = {s.name: s for s in st.scenario_plan(config, stress=True)}
    base = plan["base"].key(config)
    assert plan["floor=0.9"].key(config) == base
    assert plan["shocks=off"].key(config) == base
    assert plan["shocks=on"].key(config) != base
    assert plan["holding_rate=0.4"].key(config) != base


def test_transit_slots_must_fit_the_longest_stress_lead_time() -> None:
    with pytest.raises(ValidationError, match="transit_slots"):
        ef.config("env.transit_slots=6")


def test_duplicate_names_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    config = _config()
    monkeypatch.setattr(st, "floor_scenarios", lambda _c: [st.base_case()])
    with pytest.raises(ValueError, match="duplicate"):
        st.scenario_plan(config, stress=False)
