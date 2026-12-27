"""Joint Kelly sizing of several contracts on one set of mutually exclusive outcomes.

Outcome ``k`` has probability ``p_k``. Contract ``i`` costs ``c_i`` per unit, fee included, and
pays 0 or 1 in each outcome. With ``W_k`` the cash plus the payoff in outcome ``k`` of positions
already held, full Kelly buys the units ``x`` that solve

    maximise    sum_k p_k log(W_k + sum_i x_i (payoff_ik - c_i))
    subject to  x_i >= 0,  sum_i c_i x_i <= cash,  wealth positive in every outcome.

The problem is concave. It is solved by a log-barrier Newton method, and the answer is accepted
only if an upper bound on its shortfall from the optimum (which follows from concavity and the
analytic gradient) is negligible. Fractional Kelly multiplies the full-Kelly ``x`` by a number in
``(0, 1]``. When the contracts together cover all outcomes, ``x`` need not be unique; wealth by
outcome is, wherever ``p_k > 0``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

_MU_START, _MU_END = 1e-1, 1e-11  # barrier weights
_MAX_NEWTON = 60  # steps per barrier weight
_GAP_TOL = 1e-8  # largest accepted shortfall in expected log wealth
_SNAP = 1e-6  # spend shares below this are tried as exact zeros


@dataclass(frozen=True)
class JointKellyResult:
    """The added position and what it leads to, at the requested Kelly fraction.

    contracts:            units of each contract to add.
    wealth:               wealth in each outcome after adding them.
    expected_log_growth:  ``sum_k p_k log(wealth_k / W_k)``, the gain over adding nothing.
    """

    contracts: NDArray[np.float64]
    wealth: NDArray[np.float64]
    expected_log_growth: float


def _gap(
    y: NDArray[np.float64],
    p: NDArray[np.float64],
    base: NDArray[np.float64],
    net: NDArray[np.float64],
) -> float:
    """Upper bound on ``optimum - value(y)`` over ``{y >= 0, sum(y) <= 1}``.

    By concavity the shortfall is at most ``max_z grad . (z - y)``, and that maximum is at a
    corner of the simplex. It is zero exactly when the KKT conditions hold.
    """
    wealth = base + y @ net
    if np.any(wealth <= 0.0):
        return float("inf")
    grad = net @ (p / wealth)
    return float(max(grad.max(), 0.0) - grad @ y)


def _solve(
    p: NDArray[np.float64], base: NDArray[np.float64], net: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Optimal spend shares ``y`` of the cash, with ``base`` and ``net`` in units of cash."""
    n = len(net)
    if _gap(np.zeros(n), p, base, net) <= 1e-12:
        return np.zeros(n)

    def barrier(y: NDArray[np.float64], mu: float) -> float:
        wealth = base + y @ net
        slack = 1.0 - y.sum()
        if np.any(y <= 0.0) or slack <= 0.0 or np.any(wealth <= 0.0):
            return float("inf")
        return float(-p @ np.log(wealth) - mu * (np.log(y).sum() + np.log(slack)))

    # Half the cash at most, and less if needed to keep every outcome's wealth positive.
    y = np.full(n, min(0.5, 0.5 * float(base.min())) / n)
    mu = _MU_START
    while True:
        for _ in range(_MAX_NEWTON):
            wealth = base + y @ net
            slack = 1.0 - y.sum()
            grad = -net @ (p / wealth) - mu / y + mu / slack
            hess = (net * (p / wealth**2)) @ net.T + np.diag(mu / y**2) + mu / slack**2
            # Rescaled to a unit diagonal, with a tiny ridge because duplicate or covering
            # contracts make the matrix singular to rounding as the barrier weight shrinks.
            unit = y / np.sqrt(np.diag(hess) * y**2)
            system = hess * np.outer(unit, unit) + 1e-12 * np.eye(n)
            step = unit * np.linalg.solve(system, -unit * grad)
            decrement = float(-grad @ step)
            if decrement <= 1e-3 * mu:
                break
            value = barrier(y, mu)
            t = 1.0
            while t > 1e-10 and barrier(y + t * step, mu) > value - 0.25 * t * decrement:
                t *= 0.5
            if t <= 1e-10:
                break
            y = y + t * step
        if mu <= _MU_END:
            break
        mu *= 0.1

    snapped = np.where(y < _SNAP, 0.0, y)
    if _gap(snapped, p, base, net) <= _GAP_TOL:
        y = snapped
    if not _gap(y, p, base, net) <= _GAP_TOL:
        raise RuntimeError("joint Kelly solver did not reach the optimum")
    return y


def joint_kelly(
    probs: ArrayLike,
    payoff: ArrayLike,
    costs: ArrayLike,
    cash: float,
    held: ArrayLike | None = None,
    fraction: float = 0.1,
) -> JointKellyResult:
    """Units of each contract to add, at ``fraction`` of the full-Kelly added stake.

    ``probs`` has one entry per outcome, ``payoff`` is ``(contracts, outcomes)`` of 0 and 1,
    ``costs`` is the all-in unit cost of each contract, and ``held`` is the payoff by outcome of
    the positions already held (none by default).
    """
    p = np.asarray(probs, dtype=np.float64)
    pay = np.asarray(payoff, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    if p.ndim != 1 or not np.all(p >= 0.0) or not abs(float(p.sum()) - 1.0) <= 1e-9:
        raise ValueError("probs must be non-negative and sum to 1")
    if c.ndim != 1 or c.size == 0 or not np.all((c > 0.0) & (c < 1.0)):
        raise ValueError("costs must be strictly between 0 and 1")
    if pay.shape != (c.size, p.size) or not np.all((pay == 0.0) | (pay == 1.0)):
        raise ValueError("payoff must be a (contracts, outcomes) array of 0 and 1")
    if not (cash > 0.0 and np.isfinite(cash)):
        raise ValueError("cash must be positive and finite")
    extra = np.zeros(p.size) if held is None else np.asarray(held, dtype=np.float64)
    if extra.shape != p.shape or not np.all((extra >= 0.0) & np.isfinite(extra)):
        raise ValueError("held must be a non-negative payoff for each outcome")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")

    p = p / p.sum()
    before = cash + extra
    # y_i = c_i x_i / cash, so each unit of y_i returns payoff_ik / c_i - 1.
    y = _solve(p, before / cash, pay / c[:, None] - 1.0)
    contracts = fraction * y * cash / c
    wealth = before + contracts @ (pay - c[:, None])
    live = p > 0.0
    growth = float(p[live] @ np.log(wealth[live] / before[live]))
    return JointKellyResult(contracts, wealth, growth)
