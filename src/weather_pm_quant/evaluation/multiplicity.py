"""Multiple testing: Benjamini-Hochberg and Holm for many tests."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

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
