"""Controls that choose legs from prices, not from a forecast, and a paired comparison.

Legs are rows of aligned arrays; ``entry_idx`` holds the rows a strategy bought. Both controls
trade only on dates where the strategy has an entry, and neither looks at outcomes.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from weather_pm_quant.evaluation import date_cluster_bootstrap

# Price distances are rounded before comparison so that equal tick distances tie exactly.
_DECIMALS = 9


def favourite_control(
    date: ArrayLike, ask: ArrayLike, entry_idx: NDArray[np.intp]
) -> NDArray[np.intp]:
    """For each date with an entry, the leg of that date with the highest ask.

    Ties take the lowest index. The result is ordered by date; the leg may itself be an entry.
    """
    d, q = np.asarray(date), np.asarray(ask, dtype=np.float64)
    picks: list[int] = []
    for day in np.unique(d[entry_idx]):
        rows = np.flatnonzero(d == day)
        picks.append(int(rows[np.argmax(q[rows])]))
    return np.array(picks, dtype=np.intp)


def price_matched_control(
    date: ArrayLike, ask: ArrayLike, entry_idx: NDArray[np.intp]
) -> NDArray[np.intp]:
    """Per entry, the non-entry leg of the same date with the nearest ask, or ``-1`` if none.

    Aligned with ``entry_idx``. Ties take the lowest index. Matching is with replacement, so one
    leg can serve several entries.
    """
    d, q = np.asarray(date), np.asarray(ask, dtype=np.float64)
    entered = np.zeros(d.size, dtype=np.bool_)
    entered[entry_idx] = True
    out = np.full(len(entry_idx), -1, dtype=np.intp)
    for k, i in enumerate(entry_idx):
        rows = np.flatnonzero((d == d[i]) & ~entered)
        if rows.size:
            out[k] = rows[np.argmin(np.round(np.abs(q[rows] - q[i]), _DECIMALS))]
    return out


def paired_difference(
    date: ArrayLike,
    y: ArrayLike,
    ask: ArrayLike,
    fee: ArrayLike,
    entry_idx: NDArray[np.intp],
    control_idx: NDArray[np.intp],
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    """Mean over dates of (strategy's mean gap minus control's mean gap), with a 95% interval.

    The gap of a leg is ``y - ask - fee``. Only dates that both sides trade are used, each with
    equal weight; ``-1`` entries of ``control_idx`` are ignored. The percentile interval resamples
    dates. Returns ``diff``, ``ci_low``, ``ci_high`` and ``n_dates``.
    """
    d = np.asarray(date)
    gain = (
        np.asarray(y, dtype=np.float64)
        - np.asarray(ask, dtype=np.float64)
        - np.asarray(fee, dtype=np.float64)
    )

    def by_date(idx: NDArray[np.intp]) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        days, inverse = np.unique(d[idx], return_inverse=True)
        return days, np.bincount(inverse, weights=gain[idx]) / np.bincount(inverse)

    s_days, s_mean = by_date(entry_idx)
    c_days, c_mean = by_date(control_idx[control_idx >= 0])
    days, s_at, c_at = np.intersect1d(s_days, c_days, assume_unique=True, return_indices=True)
    if days.size == 0:
        raise ValueError("strategy and control share no date")
    boot = date_cluster_bootstrap(days, s_mean[s_at] - c_mean[c_at], n_boot=n_boot, seed=seed)
    return {
        "diff": boot.estimate,
        "ci_low": boot.ci_low,
        "ci_high": boot.ci_high,
        "n_dates": float(days.size),
    }
