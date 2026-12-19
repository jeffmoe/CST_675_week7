"""Tests for the observation vector and its feature spec (rl_inventory.env.observation)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from fixtures import engine_factory as ef
from rl_inventory.env.observation import (
    DayInputs,
    FeatureSpec,
    ObservationBuilder,
    ObservationError,
    build_feature_spec,
)

SLOTS = ef.config().env.transit_slots


@pytest.fixture
def spec() -> FeatureSpec:
    return build_feature_spec(ef.config())


def day(n: int = 1, **changes: object) -> DayInputs:
    values: dict[str, object] = {
        "on_hand": np.full(n, 6),
        "pipeline": np.tile(np.r_[2, 0, 4, np.zeros(SLOTS - 3, dtype=int)], (n, 1)),
        "recent_demand": np.tile(np.r_[np.zeros(21), np.full(7, 4.0)], (n, 1)),
        "weekday": 0,
        "month": 1,
        "events": np.array([False, False, False, True]),
        "snap": np.ones(n),
        "price_change": np.full(n, -0.2),
        "lead_time_mean": 2.15,
        "lead_time_std": 0.5,
        "on_time_rate": np.full(n, 0.9),
        "warehouse_fill_ratio": 0.95,
    }
    values.update(changes)
    return DayInputs(**values)  # type: ignore[arg-type]


def builder(spec: FeatureSpec, mu: float = 2.0, n: int = 1) -> ObservationBuilder:
    return ObservationBuilder(
        spec,
        np.asarray(["TX_1"] * n),
        np.asarray(["HOBBIES"] * n),
        np.asarray(["HOBBIES_2"] * n),
        np.full(n, mu),
    )


def test_spec_layout(spec: FeatureSpec) -> None:
    assert [f.index for f in spec.features] == list(range(spec.size))
    assert len(set(spec.names)) == spec.size
    assert spec.names[0] == "on_hand"
    assert spec.block("transit_") == slice(1, 1 + SLOTS)
    assert spec.n_transit_slots == 8
    expected = 1 + SLOTS + 4 + 4 + 4 + 1 + 1 + 10 + 3 + 7 + 5
    assert spec.size == expected
    assert (spec.low < spec.high).all()
    assert spec.features[spec.index("on_hand")].scaling == "units / mu"


def test_spec_round_trips_through_json(spec: FeatureSpec) -> None:
    again = FeatureSpec.from_dict(json.loads(json.dumps(spec.to_dict())))
    assert again == spec


def test_values(spec: FeatureSpec) -> None:
    obs = builder(spec).build(day())[0]
    get = {name: obs[i] for i, name in enumerate(spec.names)}
    assert get["on_hand"] == pytest.approx(3.0)
    assert [get[f"transit_{j}"] for j in range(1, 6)] == pytest.approx([1, 0, 2, 0, 0])
    assert get["demand_mean_7"] == pytest.approx(2.0)
    assert get["demand_std_7"] == pytest.approx(0.0)
    assert get["demand_mean_28"] == pytest.approx(0.5)
    assert get["demand_std_28"] == pytest.approx(np.std(np.r_[np.zeros(21), [4.0] * 7], ddof=1) / 2)
    assert get["weekday_sin"] == pytest.approx(0.0)
    assert get["weekday_cos"] == pytest.approx(1.0)
    assert get["month_cos"] == pytest.approx(1.0)
    assert get["event_Sporting"] == 1.0
    assert get["event_Cultural"] == 0.0
    assert get["snap"] == 1.0
    assert get["price_change_vs_4wk"] == pytest.approx(-0.2)
    assert get["store_TX_1"] == 1.0
    assert sum(get[f"store_{s}"] for s in spec.stores) == 1.0
    assert get["cat_HOBBIES"] == 1.0
    assert get["dept_HOBBIES_2"] == 1.0
    assert get["log_mu"] == pytest.approx(np.log(2.0))
    assert get["lead_time_mean"] == pytest.approx(2.15 / SLOTS)
    assert get["lead_time_std"] == pytest.approx(0.5 / SLOTS)
    assert get["on_time_rate"] == pytest.approx(0.9)
    assert get["warehouse_fill_ratio"] == pytest.approx(0.95)


def test_values_are_clipped_and_finite(spec: FeatureSpec) -> None:
    obs = builder(spec, mu=0.05).build(
        day(on_hand=np.array([10_000]), price_change=np.array([np.nan]))
    )[0]
    assert obs[spec.index("on_hand")] == spec.features[0].high
    assert obs[spec.index("price_change_vs_4wk")] == 0.0
    assert np.isfinite(obs).all()
    big = builder(spec).build(day(price_change=np.array([5.0])))[0]
    assert big[spec.index("price_change_vs_4wk")] == pytest.approx(1.0)


def test_rows_are_independent(spec: FeatureSpec) -> None:
    obs = builder(spec, n=3).build(day(n=3, on_hand=np.array([0, 2, 4])))
    assert obs[:, 0].tolist() == pytest.approx([0.0, 1.0, 2.0])


def test_unknown_ids_and_bad_mu_rejected(spec: FeatureSpec) -> None:
    with pytest.raises(ObservationError, match="store"):
        ObservationBuilder(
            spec, np.asarray(["XX_9"]), np.asarray(["FOODS"]), np.asarray(["FOODS_1"]), np.ones(1)
        )
    with pytest.raises(ObservationError, match="mu"):
        builder(spec, mu=0.0)
