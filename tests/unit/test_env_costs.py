"""Tests for the daily cost and reward (rl_inventory.env.costs)."""

from __future__ import annotations

import numpy as np
import pytest

from rl_inventory.env.costs import daily_cost, unit_costs


def rates(price: float | list[float] = 10.0, beta: float = 0.5, k: float = 2.0):  # type: ignore[no-untyped-def]
    return unit_costs(
        price,
        gross_margin=0.24,
        holding_rate=0.25,
        beta=beta,
        fixed_order_cost=k,
        days_per_year=365,
    )


def test_unit_cost_formulas() -> None:
    r = rates()
    assert r.unit_cost == pytest.approx(7.6)  # (1 - 0.24) * 10
    assert r.holding == pytest.approx(0.25 * 7.6 / 365)
    assert r.margin == pytest.approx(2.4)
    assert r.goodwill == pytest.approx(1.2)
    assert r.lost_sale == pytest.approx(3.6)
    assert r.fixed_order == 2.0


@pytest.mark.parametrize("beta", [0.0, 0.5, 1.0])
def test_goodwill_scales_with_beta(beta: float) -> None:
    assert rates(beta=beta).goodwill == pytest.approx(beta * 2.4)


def test_daily_cost_components_and_reward() -> None:
    r = rates([10.0, 20.0])
    cost = daily_cost(on_hand_end=[4, 0], lost=[0, 3], ordered=[5, 0], rates=r)
    np.testing.assert_allclose(cost.holding, [4 * 0.25 * 7.6 / 365, 0.0])
    np.testing.assert_allclose(cost.lost_sales, [0.0, 3 * 7.2])
    np.testing.assert_allclose(cost.ordering, [2.0, 0.0])
    np.testing.assert_allclose(cost.total, cost.holding + cost.lost_sales + cost.ordering)
    assert cost.reward == pytest.approx(-cost.total.sum())


def test_order_cost_is_charged_once_per_order() -> None:
    cost = daily_cost(on_hand_end=[0, 0], lost=[0, 0], ordered=[1, 500], rates=rates())
    np.testing.assert_allclose(cost.ordering, [2.0, 2.0])


@pytest.mark.parametrize(
    ("price", "margin", "holding", "beta", "k"),
    [
        (-1.0, 0.24, 0.25, 0.5, 0.0),
        (np.nan, 0.24, 0.25, 0.5, 0.0),
        (1.0, 1.0, 0.25, 0.5, 0.0),
        (1.0, 0.24, -0.1, 0.5, 0.0),
        (1.0, 0.24, 0.25, -1.0, 0.0),
        (1.0, 0.24, 0.25, 0.5, -1.0),
    ],
)
def test_invalid_inputs_rejected(
    price: float, margin: float, holding: float, beta: float, k: float
) -> None:
    with pytest.raises(ValueError, match="must"):
        unit_costs(
            price,
            gross_margin=margin,
            holding_rate=holding,
            beta=beta,
            fixed_order_cost=k,
            days_per_year=365,
        )
