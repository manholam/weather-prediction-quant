"""The cost function and prices of the logarithmic market scoring rule (Hanson 2003).

``C(q) = b * ln(sum_i exp(q_i / b))``; its gradient is the price vector. That trading against it is
a sequential logarithmic scoring rule is proved in ``docs/theory/lmsr_log_score.md``.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import logsumexp

Floats = NDArray[np.float64]


def lmsr_cost(q: ArrayLike, b: float) -> float:
    """LMSR cost function ``C(q) = b * ln(sum_i exp(q_i / b))`` (numerically stable)."""
    if b <= 0.0:
        raise ValueError("b must be positive")
    qa = np.asarray(q, dtype=np.float64)
    return float(b * logsumexp(qa / b))


def lmsr_prices(q: ArrayLike, b: float) -> Floats:
    """Instantaneous prices ``p_i = exp(q_i / b) / sum_j exp(q_j / b)``; the gradient of ``C``."""
    if b <= 0.0:
        raise ValueError("b must be positive")
    qa = np.asarray(q, dtype=np.float64) / b
    return np.asarray(np.exp(qa - logsumexp(qa)), dtype=np.float64)
