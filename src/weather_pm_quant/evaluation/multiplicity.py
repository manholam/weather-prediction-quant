"""Multiple testing: Benjamini-Hochberg, Holm and the max-statistic hurdle for many tests."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

Floats = NDArray[np.float64]


def benjamini_hochberg(p: ArrayLike, q: float = 0.10) -> NDArray[np.bool_]:
    """Benjamini-Hochberg (1995) step-up procedure: the rejection mask, in input order.

    With sorted p-values ``p_(1) <= ... <= p_(m)``, find the largest ``k`` with
    ``p_(k) <= k * q / m`` and reject the ``k`` smallest. Controls the false discovery rate at
    ``q`` for independent tests. ``q = 0.10`` is an illustrative default.
    """
    pa = np.asarray(p, dtype=np.float64).ravel()
    if not 0.0 < q < 1.0 or not np.all((pa >= 0.0) & (pa <= 1.0)):
        raise ValueError("need 0 < q < 1 and p-values in [0, 1]")
    m = pa.size
    ordered = np.sort(pa)
    passing = np.flatnonzero(ordered <= q * np.arange(1, m + 1) / max(m, 1))
    if passing.size == 0:
        return np.zeros(m, dtype=np.bool_)
    return np.asarray(pa <= ordered[passing[-1]], dtype=np.bool_)


def holm_bonferroni(p: ArrayLike, alpha: float = 0.05) -> NDArray[np.bool_]:
    """Holm (1979) step-down procedure: the rejection mask, in input order.

    With sorted p-values ``p_(1) <= ... <= p_(m)``, reject in that order while
    ``p_(i) <= alpha / (m - i + 1)`` and stop at the first failure. Controls the family-wise
    error rate at ``alpha`` under any dependence between the tests.
    """
    pa = np.asarray(p, dtype=np.float64).ravel()
    if not 0.0 < alpha < 1.0 or not np.all((pa >= 0.0) & (pa <= 1.0)):
        raise ValueError("need 0 < alpha < 1 and p-values in [0, 1]")
    ordered = np.sort(pa)
    failing = np.flatnonzero(ordered > alpha / np.arange(pa.size, 0, -1))
    n_rejected = int(failing[0]) if failing.size else pa.size
    if n_rejected == 0:
        return np.zeros(pa.size, dtype=np.bool_)
    return np.asarray(pa <= ordered[n_rejected - 1], dtype=np.bool_)


def max_stat_hurdle(m: int) -> float:
    """``sqrt(2 ln m)``: leading-order (asymptotic) size of the largest of ``m`` N(0, 1) draws.

    It is a yardstick for "what the best of ``m`` null cells looks like", not a test with a
    chosen error rate: see :func:`max_stat_fwer` for the rate it actually has.
    """
    if m < 1:
        raise ValueError("m must be >= 1")
    return float(np.sqrt(2.0 * np.log(m)))


def max_stat_fwer(m: int, two_sided: bool = True) -> float:
    """Chance that any of ``m`` independent N(0, 1) statistics exceeds the hurdle.

    ``1 - (1 - tail)**m`` with ``tail = 2 * (1 - Phi(h))`` for ``|z| > h`` (``two_sided``) or
    ``1 - Phi(h)`` for ``z > h``, and ``h = max_stat_hurdle(m)``.
    """
    tail = float(stats.norm.sf(max_stat_hurdle(m))) * (2.0 if two_sided else 1.0)
    return float(1.0 - (1.0 - tail) ** m)


def empirical_max_null(m: int, reps: int, seed: int) -> Floats:
    """``reps`` draws of ``max |z|`` over ``m`` independent standard normal statistics."""
    if m < 1 or reps < 1:
        raise ValueError("need m >= 1 and reps >= 1")
    z = np.random.default_rng(seed).standard_normal((reps, m))
    return np.asarray(np.abs(z).max(axis=1), dtype=np.float64)
