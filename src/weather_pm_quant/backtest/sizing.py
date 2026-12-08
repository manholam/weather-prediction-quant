"""Total PnL as a function of the dollar stake put on each entry's depth ladder.

Every entry gets the same stake. A stake buys level by level (``walk_ladder``), so the marginal
contract gets dearer and a stake beyond the whole book buys no more.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from weather_pm_quant.backtest.ladder import walk_ladder
from weather_pm_quant.evaluation import date_cluster_bootstrap
from weather_pm_quant.schemas import BookLevel

Floats = NDArray[np.float64]

# Coverage level of the percentile interval of the resampled maximiser (illustrative).
CI_LEVEL = 0.95


@dataclass(frozen=True)
class SizeCurve:
    """Realised total PnL by stake, its bootstrap lower curve and the stakes read off them."""

    stakes: Floats
    total_pnl: Floats
    s_star: float  # in-sample maximiser of total_pnl
    s0: float | None  # first stake above s_star with total_pnl <= 0
    s_lb: float  # in-sample maximiser of lb_curve
    lb_curve: Floats  # pointwise q-quantile of the resampled total_pnl
    s_star_ci: tuple[float, float]  # CI_LEVEL percentile interval of the resampled maximiser


def _fills(levels: Sequence[BookLevel], fee_rate: float, stakes: Floats) -> tuple[Floats, Floats]:
    """Contracts bought and cash spent at each stake."""
    pairs = np.array([walk_ladder(levels, float(s), fee_rate) for s in stakes], dtype=np.float64)
    return pairs[:, 0], pairs[:, 1]


def expected_pnl_curve(
    levels: Sequence[BookLevel], p: float, fee_rate: float, stakes: ArrayLike
) -> Floats:
    """Expected PnL of one entry by stake: ``p * contracts(s) - cash(s)``."""
    contracts, cash = _fills(levels, fee_rate, np.asarray(stakes, dtype=np.float64))
    return np.asarray(p * contracts - cash, dtype=np.float64)


def curve_extrema(
    stakes: ArrayLike, pnl: ArrayLike, tol: float = 1e-9
) -> tuple[float, float | None]:
    """The smallest maximising stake and the first later stake where the PnL is back to zero.

    ``stakes`` must be ascending. ``s_star`` is the smallest stake with ``pnl >= max(pnl) - tol``;
    ``s0`` the smallest stake above it with ``pnl <= tol``, or ``None`` if the curve has no such
    stake on the grid (for example when the books are used up while the PnL is still positive).
    """
    s = np.asarray(stakes, dtype=np.float64)
    v = np.asarray(pnl, dtype=np.float64)
    s_star = float(s[np.flatnonzero(v >= v.max() - tol)[0]])
    back = np.flatnonzero((s > s_star) & (v <= tol))
    return s_star, float(s[back[0]]) if back.size else None


def size_curve(
    ladders: Sequence[Sequence[BookLevel]],
    y: ArrayLike,
    date: ArrayLike,
    fee_rate: float,
    stakes: ArrayLike,
    n_boot: int,
    seed: int,
    q: float = 0.05,
) -> SizeCurve:
    """Size curve of a set of entries, with date-clustered bootstrap uncertainty.

    ``total_pnl(s) = sum_i [contracts_i(s) * y_i - cash_i(s)]``. Whole dates are resampled with
    replacement, the same draws at every stake, so each replicate is a whole curve. ``lb_curve``
    is the ``q``-quantile of the replicates stake by stake (pointwise, not a simultaneous band);
    ``q = 0.05`` is an illustrative default.
    """
    s = np.asarray(stakes, dtype=np.float64)
    won = np.asarray(y, dtype=np.float64)
    d = np.asarray(date)
    if not len(ladders) == won.size == d.size:
        raise ValueError("ladders, y and date must have one item per entry")
    pnl = np.empty((won.size, s.size), dtype=np.float64)
    for i, levels in enumerate(ladders):
        contracts, cash = _fills(levels, fee_rate, s)
        pnl[i] = contracts * won[i] - cash

    # The draws depend only on the seed and the dates, so the columns share them.
    reps = np.column_stack(
        [
            date_cluster_bootstrap(
                d, pnl[:, k], statistic=lambda v: float(v.sum()), n_boot=n_boot, seed=seed
            ).replicates
            for k in range(s.size)
        ]
    )
    total = np.asarray(pnl.sum(axis=0), dtype=np.float64)
    lower = np.asarray(np.quantile(reps, q, axis=0), dtype=np.float64)
    s_star, s0 = curve_extrema(s, total)
    lo, hi = np.quantile(
        [curve_extrema(s, r)[0] for r in reps], [(1.0 - CI_LEVEL) / 2.0, (1.0 + CI_LEVEL) / 2.0]
    )
    return SizeCurve(
        stakes=s,
        total_pnl=total,
        s_star=s_star,
        s0=s0,
        s_lb=curve_extrema(s, lower)[0],
        lb_curve=lower,
        s_star_ci=(float(lo), float(hi)),
    )
