"""Edge identity, per-dollar return decomposition and hit rate against price.

An entry buys one contract paying 1 on the event, at ask ``q`` with fee ``f``. With outcome
``y`` in {0, 1} the net gain per contract is ``g = y - q - f``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

from weather_pm_quant.evaluation import wilson_interval

Floats = NDArray[np.float64]


@dataclass(frozen=True)
class EdgeIdentity:
    """Mean per contract: ``gap = hit - ask - fee``."""

    hit: float
    ask: float
    fee: float
    gap: float


@dataclass(frozen=True)
class PerDollar:
    """Decomposition of the mean return per dollar of ask price.

    With ``r_i = g_i / q_i`` and ``w_i = 1 / q_i``::

        mean_return = price_term + cov_term          price_term = gbar * wbar
        price_term  = gbar_over_qbar + jensen_term   jensen_term = gbar * (wbar - 1 / qbar)

    ``cov_term`` is the population (``ddof=0``) covariance of ``g`` and ``w``. ``wbar >= 1 / qbar``
    by Jensen's inequality, so ``jensen_term`` has the sign of ``gbar`` or is zero.
    """

    mean_return: float
    gbar_over_qbar: float
    price_term: float
    jensen_term: float
    cov_term: float


def _entries(y: ArrayLike, ask: ArrayLike, fee: ArrayLike) -> tuple[Floats, Floats, Floats]:
    ya = np.asarray(y, dtype=np.float64).ravel()
    qa = np.asarray(ask, dtype=np.float64).ravel()
    fa = np.asarray(fee, dtype=np.float64).ravel()
    if ya.size == 0 or not ya.shape == qa.shape == fa.shape:
        raise ValueError("y, ask and fee must be non-empty and of equal length")
    return ya, qa, fa


def edge_identity(y: ArrayLike, ask: ArrayLike, fee: ArrayLike) -> EdgeIdentity:
    """Mean gain per contract as hit rate minus mean ask minus mean fee."""
    ya, qa, fa = _entries(y, ask, fee)
    hit, q, f = float(ya.mean()), float(qa.mean()), float(fa.mean())
    return EdgeIdentity(hit, q, f, hit - q - f)


def per_dollar_decomposition(y: ArrayLike, ask: ArrayLike, fee: ArrayLike) -> PerDollar:
    """Split ``mean(g / ask)`` as described in :class:`PerDollar` (asks must be positive)."""
    ya, qa, fa = _entries(y, ask, fee)
    if np.any(qa <= 0.0):
        raise ValueError("ask must be positive")
    g = ya - qa - fa
    w = 1.0 / qa
    gbar, wbar, qbar = float(g.mean()), float(w.mean()), float(qa.mean())
    return PerDollar(
        mean_return=float(np.mean(g / qa)),
        gbar_over_qbar=gbar / qbar,
        price_term=gbar * wbar,
        jensen_term=gbar * (wbar - 1.0 / qbar),
        cov_term=float(np.mean((g - gbar) * (w - wbar))),
    )


def hit_rate_sample_size(
    pi0: float, delta: float, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Entries needed to detect a hit rate ``pi0 + delta`` against ``pi0`` (not rounded).

    One-sided test, normal approximation, independent entries::

        n = ((z_{1-alpha} sqrt(pi0 (1 - pi0)) + z_{power} sqrt(pi1 (1 - pi1))) / delta) ** 2

    with ``pi1 = pi0 + delta``. ``pi0`` is the break-even hit rate, the all-in price
    ``ask + fee``. ``alpha = 0.05`` and ``power = 0.8`` are illustrative defaults.
    """
    pi1 = pi0 + delta
    if not (0.0 < pi0 < pi1 < 1.0 and 0.0 < alpha < 1.0 and 0.0 < power < 1.0):
        raise ValueError("need 0 < pi0 < pi0 + delta < 1 and alpha, power in (0, 1)")
    z_alpha, z_power = float(stats.norm.isf(alpha)), float(stats.norm.ppf(power))
    spread = z_alpha * np.sqrt(pi0 * (1.0 - pi0)) + z_power * np.sqrt(pi1 * (1.0 - pi1))
    return float((spread / delta) ** 2)


def hit_vs_ask_bins(y: ArrayLike, ask: ArrayLike, n_bins: int = 5) -> list[dict[str, float]]:
    """Hit rate by quantile bin of the ask, each with its 95% Wilson interval.

    The edges are the ``k / n_bins`` quantiles of ``ask``; a bin holds ``lower <= ask < upper``
    (the last also holds the maximum), so tied asks share a bin, bin sizes can differ and empty
    bins are left out. The Wilson interval treats entries as independent. ``n_bins = 5`` is an
    illustrative default.
    """
    ya = np.asarray(y, dtype=np.float64).ravel()
    qa = np.asarray(ask, dtype=np.float64).ravel()
    if n_bins < 1 or ya.size == 0 or ya.shape != qa.shape:
        raise ValueError("need n_bins >= 1 and non-empty y, ask of equal length")
    inner = np.quantile(qa, np.arange(1, n_bins) / n_bins)
    index = np.searchsorted(inner, qa, side="right")
    out: list[dict[str, float]] = []
    for k in range(n_bins):
        rows = index == k
        n = int(rows.sum())
        if n == 0:
            continue
        wins = int(ya[rows].sum())
        low, high = wilson_interval(wins, n)
        out.append(
            {
                "n": n,
                "mean_ask": float(qa[rows].mean()),
                "hit": wins / n,
                "wilson_lo": low,
                "wilson_hi": high,
            }
        )
    return out
