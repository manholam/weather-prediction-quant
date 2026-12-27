"""Market probabilities and overround from the best quotes of an event's buckets.

An absent bid counts as 0. An absent ask has no such natural value and is an error. The
probability of a bucket is its mid price divided by the sum of the mids (multiplicative de-vig).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from weather_pm_quant.markets.devig import devig_multiplicative

Floats = NDArray[np.float64]


def mids(bid: ArrayLike, ask: ArrayLike) -> Floats:
    """Mid price of each bucket; ``NaN`` in ``bid`` means no bid."""
    bids = np.nan_to_num(np.asarray(bid, dtype=np.float64), nan=0.0)
    asks = np.asarray(ask, dtype=np.float64)
    if np.any(np.isnan(asks)):
        raise ValueError("a bucket has no ask")
    out: Floats = 0.5 * (bids + asks)
    return out


def market_probs(bid: ArrayLike, ask: ArrayLike) -> Floats:
    """Mids of one event's buckets, normalised to sum to one."""
    return devig_multiplicative(mids(bid, ask))


def overround(bid: ArrayLike, ask: ArrayLike) -> float:
    """Sum of one event's bucket mids minus one."""
    return float(mids(bid, ask).sum()) - 1.0
