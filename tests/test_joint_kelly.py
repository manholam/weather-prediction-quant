"""Joint Kelly on mutually exclusive outcomes: closed form, optimality, holdings and the demo."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from weather_pm_quant.backtest.joint_kelly import joint_kelly
from weather_pm_quant.backtest.kelly import kelly_fraction
from weather_pm_quant.companion import joint_kelly as demo
from weather_pm_quant.companion.registry import CompanionSettings
from weather_pm_quant.jsonsafe import clean_json

# Four outcomes and three nested "at or above" contracts, all with an edge.
PROBS = np.array([0.1, 0.3, 0.4, 0.2])
NESTED = np.array([[0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]], dtype=np.float64)
COSTS = np.array([0.84, 0.52, 0.17])


def _objective(probs: NDArray[np.float64], wealth: NDArray[np.float64]) -> float:
    return float(np.sum(probs * np.log(wealth)))


def _assert_kkt(
    probs: NDArray[np.float64],
    payoff: NDArray[np.float64],
    costs: NDArray[np.float64],
    cash: float,
    contracts: NDArray[np.float64],
    wealth: NDArray[np.float64],
) -> float:
    """Check the KKT conditions of the full-Kelly problem and return the budget multiplier."""
    net = payoff - costs[:, None]
    grad = net @ (probs / wealth)
    slack = cash - float(costs @ contracts)
    held = contracts > 1e-6
    ratio = grad / costs
    lam = float(ratio[held].mean()) if slack < 1e-6 * cash and held.any() else 0.0
    assert lam >= -1e-9
    assert np.all(contracts >= 0.0) and slack >= -1e-9 * cash
    assert np.all((grad - lam * costs) * cash <= 1e-6)
    np.testing.assert_allclose((grad - lam * costs)[held] * cash, 0.0, atol=1e-6)
    return lam


@pytest.mark.parametrize(("p", "price", "fee"), [(0.6, 0.5, 0.02), (0.9, 0.3, 0.05)])
def test_one_contract_equals_closed_form(p: float, price: float, fee: float) -> None:
    cost = price * (1.0 + fee)
    cash = 400.0
    res = joint_kelly([p, 1.0 - p], [[1, 0]], [cost], cash, fraction=1.0)
    expected = cash * (p - cost) / (cost * (1.0 - cost))
    assert res.contracts[0] == pytest.approx(expected, rel=1e-7)
    assert res.contracts[0] == pytest.approx(kelly_fraction(p, cost) * cash / cost, rel=1e-7)
    np.testing.assert_allclose(res.wealth, cash + expected * (np.array([1.0, 0.0]) - cost))
    growth = p * np.log(res.wealth[0] / cash) + (1 - p) * np.log(res.wealth[1] / cash)
    assert res.expected_log_growth == pytest.approx(growth)


@pytest.mark.parametrize("cost", [0.6, 0.612])
def test_no_edge_gives_exactly_zero(cost: float) -> None:
    res = joint_kelly([0.6, 0.4], [[1, 0]], [cost], 100.0, fraction=1.0)
    assert res.contracts[0] == 0.0
    assert res.expected_log_growth == 0.0


def test_kkt_conditions_hold_with_slack_budget() -> None:
    res = joint_kelly(PROBS, NESTED, COSTS, 100.0, fraction=1.0)
    assert float(COSTS @ res.contracts) < 99.0
    assert np.count_nonzero(res.contracts) >= 2
    assert _assert_kkt(PROBS, NESTED, COSTS, 100.0, res.contracts, res.wealth) == 0.0


def test_two_contracts_match_a_brute_force_grid() -> None:
    payoff, costs = NESTED[[0, 2]], COSTS[[0, 2]]
    res = joint_kelly(PROBS, payoff, costs, 1.0, fraction=1.0)
    spend = np.linspace(0.0, 0.999, 1000)
    a, b = np.meshgrid(spend, spend, indexing="ij")
    units = np.stack([a / costs[0], b / costs[1]], axis=-1)
    wealth = 1.0 + units @ (payoff - costs[:, None])
    ok = (a + b <= 1.0) & np.all(wealth > 0.0, axis=-1)
    value = np.full(a.shape, -np.inf)
    value[ok] = np.log(wealth[ok]) @ PROBS
    best = np.unravel_index(int(np.argmax(value)), value.shape)
    assert _objective(PROBS, res.wealth) >= value[best] - 1e-12
    np.testing.assert_allclose(costs * res.contracts, [a[best], b[best]], atol=3e-3)


def test_spending_constraint_binds_when_every_outcome_pays_cheaply() -> None:
    probs = np.array([0.5, 0.5])
    payoff = np.eye(2)
    costs = np.array([0.4, 0.45])
    res = joint_kelly(probs, payoff, costs, 100.0, fraction=1.0)
    assert float(costs @ res.contracts) == pytest.approx(100.0, rel=1e-7)
    assert _assert_kkt(probs, payoff, costs, 100.0, res.contracts, res.wealth) > 0.0


def test_covering_contracts_at_fair_total_cost_have_determined_wealth() -> None:
    # Stakes are not unique (a set of both costs 1 and pays 1), wealth by outcome is.
    res = joint_kelly([0.7, 0.3], np.eye(2), [0.5, 0.5], 100.0, fraction=1.0)
    np.testing.assert_allclose(res.wealth, [140.0, 60.0], rtol=1e-6)


def test_holding_lowers_the_added_stake_where_it_pays() -> None:
    base = joint_kelly([0.6, 0.4], [[1, 0]], [0.5], 100.0, fraction=1.0)
    held = joint_kelly([0.6, 0.4], [[1, 0]], [0.5], 100.0, held=[30.0, 0.0], fraction=1.0)
    assert 0.0 < held.contracts[0] < base.contracts[0] - 1.0
    # Held wealth W enters as p log(W_0 + x (1 - c)) + (1 - p) log(W_1 - x c).
    x = (0.6 * 0.5 * 100.0 - 0.4 * 0.5 * 130.0) / (0.5 * 0.5)
    assert held.contracts[0] == pytest.approx(x, rel=1e-6)


def test_holding_raises_the_stake_in_a_hedging_contract() -> None:
    base = joint_kelly([0.6, 0.4], [[0, 1]], [0.41], 100.0, fraction=1.0)
    held = joint_kelly([0.6, 0.4], [[0, 1]], [0.41], 100.0, held=[50.0, 0.0], fraction=1.0)
    assert base.contracts[0] == 0.0
    assert held.contracts[0] > 1.0


def test_wealth_is_positive_even_when_a_loss_has_no_probability() -> None:
    res = joint_kelly([1.0, 0.0], [[1, 0]], [0.5], 100.0, fraction=1.0)
    assert np.all(res.wealth > 0.0)
    assert res.contracts[0] == pytest.approx(200.0, rel=1e-6)
    assert res.expected_log_growth == pytest.approx(np.log(2.0), rel=1e-6)


def test_fraction_scales_the_added_stake() -> None:
    held = [0.0, 0.0, 10.0, 10.0]
    full = joint_kelly(PROBS, NESTED, COSTS, 100.0, held=held, fraction=1.0)
    part = joint_kelly(PROBS, NESTED, COSTS, 100.0, held=held, fraction=0.3)
    default = joint_kelly(PROBS, NESTED, COSTS, 100.0, held=held)
    np.testing.assert_allclose(part.contracts, 0.3 * full.contracts)
    np.testing.assert_allclose(default.contracts, 0.1 * full.contracts)
    before = 100.0 + np.array(held)
    np.testing.assert_allclose(part.wealth, before + part.contracts @ (NESTED - COSTS[:, None]))
    assert part.expected_log_growth == pytest.approx(
        _objective(PROBS, part.wealth) - _objective(PROBS, before)
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"probs": [0.6, 0.6]},
        {"probs": [1.2, -0.2]},
        {"probs": [np.nan, 1.0]},
        {"payoff": [[1, 0, 0]]},
        {"payoff": [[2, 0]]},
        {"costs": [0.0]},
        {"costs": [1.0]},
        {"costs": [0.5, 0.5]},
        {"cash": 0.0},
        {"cash": np.inf},
        {"held": [1.0]},
        {"held": [-1.0, 0.0]},
        {"fraction": 0.0},
        {"fraction": 1.5},
    ],
)
def test_rejects_bad_inputs(bad: dict[str, Any]) -> None:
    args: dict[str, Any] = {"probs": [0.6, 0.4], "payoff": [[1, 0]], "costs": [0.5], "cash": 1.0}
    with pytest.raises(ValueError):
        joint_kelly(**(args | bad))


def test_demo_results_and_figure(tmp_path: Path) -> None:
    res = clean_json(demo.run(CompanionSettings().scaled(0.04)))
    assert res["headline_fraction"] == 0.1
    assert res["fractions"] == [0.1, 0.25, 0.5, 1.0]
    assert res["n_reps"] == 20
    joint, indep = res["sizing"]["joint"], res["sizing"]["independent"]
    assert joint["expected_log_growth"][-1] >= indep["expected_log_growth"][-1]
    equal = res["sizing"]["independent_equal_spend"]
    np.testing.assert_allclose(equal["spend"], joint["spend"], rtol=1e-6)
    np.testing.assert_allclose(
        np.array(res["costs"]) @ np.array(equal["contracts"]).T, joint["spend"], 1e-5
    )
    assert joint["expected_log_growth"][-1] >= equal["expected_log_growth"][-1]
    np.testing.assert_allclose(
        res["sizing"]["independent_effective_fraction"],
        np.array(indep["spend"]) / joint["spend"][-1],
        rtol=1e-5,
    )
    assert all(v == 0.0 for v in res["no_edge"]["contracts"])
    hold = res["holding"]
    k = res["strikes"].index(hold["long_strike"])
    assert hold["long_added_contracts"][k] < hold["base_contracts"][k]
    assert sum(hold["hedge_added_contracts"]) > sum(hold["base_contracts"])
    path = tmp_path / "figures" / "joint_kelly.png"
    demo.plot(res, path)
    assert path.stat().st_size > 0


def test_an_unwanted_contract_is_exactly_zero_beside_a_wanted_one() -> None:
    res = joint_kelly([0.6, 0.4], np.eye(2), [0.5, 0.6], 100.0, fraction=1.0)
    assert res.contracts[0] > 1.0
    assert res.contracts[1] == 0.0


def test_duplicate_contracts_do_not_break_the_solver() -> None:
    # A pair paying once in each outcome for 0.3, one of them listed twice: all cash goes in,
    # split in proportion to the probabilities, so wealth is cash * p_k / cost_k.
    res = joint_kelly([0.6, 0.4], [[1, 0], [1, 0], [0, 1]], [0.1, 0.1, 0.2], 100.0, fraction=1.0)
    np.testing.assert_allclose(res.wealth, [600.0, 200.0], rtol=1e-6)
