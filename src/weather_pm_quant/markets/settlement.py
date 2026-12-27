"""Probability of each whole-degree settlement bucket under a Gaussian forecast.

A market settles on a whole number of degrees, so the bucket ``lowest`` to ``highest`` collects
the temperatures that round into it: ``F(highest + 0.5) - F(lowest - 0.5)``, with ``F`` the
forecast's distribution function in the market's own unit. The two end buckets are open tails.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from weather_pm_quant.markets.grid import normal_bucket_probs
from weather_pm_quant.schemas import Bucket


def to_settlement_unit(mean_c: float, sd_c: float, unit: str) -> tuple[float, float]:
    """A Celsius forecast's mean and spread in the market's unit, ``"C"`` or ``"F"``."""
    if unit == "C":
        return mean_c, sd_c
    if unit == "F":
        return mean_c * 9.0 / 5.0 + 32.0, sd_c * 9.0 / 5.0
    raise ValueError(f"unknown unit {unit!r}")


def settlement_bucket_probs(
    lowest: Sequence[float | None], highest: Sequence[float | None], mean: float, sd: float
) -> NDArray[np.float64]:
    """Probability of each bucket, given ``N(mean, sd^2)`` in the same unit as the bounds.

    ``lowest`` and ``highest`` are the first and last whole degree of each bucket, in order,
    missing (``None``, ``NaN`` or ``NA``) only at the open ends.
    """
    low = [None if pd.isna(v) else float(v) for v in lowest]
    high = [None if pd.isna(v) else float(v) for v in highest]
    if len(low) != len(high) or len(low) < 2:
        raise ValueError("buckets need matching lowest and highest degrees")
    tiles = low[0] is None and high[-1] is None
    for upper, lower in zip(high[:-1], low[1:], strict=True):
        tiles = tiles and upper is not None and lower is not None and lower == upper + 1.0
    if not tiles:
        raise ValueError("buckets do not tile the whole degrees")
    buckets = [
        Bucket(None if a is None else a - 0.5, None if b is None else b + 0.5)
        for a, b in zip(low, high, strict=True)
    ]
    return normal_bucket_probs(buckets, mean, sd)
