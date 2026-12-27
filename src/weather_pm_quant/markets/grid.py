"""Gaussian probability of each bucket of a partition of the temperature line."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm

from weather_pm_quant.schemas import Bucket


def normal_bucket_probs(buckets: Sequence[Bucket], mean: float, sd: float) -> NDArray[np.float64]:
    """Probability of each bucket under ``N(mean, sd^2)``; sums to one for a tiling grid."""
    if sd <= 0.0:
        raise ValueError("sd must be positive")
    lo = np.array([-np.inf if b.lower is None else b.lower for b in buckets], dtype=np.float64)
    up = np.array([np.inf if b.upper is None else b.upper for b in buckets], dtype=np.float64)
    out: NDArray[np.float64] = norm.cdf(up, loc=mean, scale=sd) - norm.cdf(lo, loc=mean, scale=sd)
    return out
