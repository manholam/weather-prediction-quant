"""A stale-quote cap: drop old books before the entry rule sees them.

A book quoted long before the decision can show a price that is no longer on offer. A rule that
buys where model probability exceeds price is drawn to the old quotes that look cheap, and
scoring those fills at the quoted price credits the difference to the rule. The *phantom* part of
a set of entries is the mean of ``(fresh_ask - ask) * (1 + fee_rate)``, so the gap at the quoted
price is the gap at the fresh price plus the phantom. It uses no outcomes.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from weather_pm_quant.companion.strategy import select_entries
from weather_pm_quant.evaluation import date_cluster_bootstrap
from weather_pm_quant.synthetic.legs import LegPanel

Floats = NDArray[np.float64]

CI_LEVEL = 0.95  # illustrative interval level


def fresh_mask(book_age_min: ArrayLike, max_age_min: float = 30.0) -> NDArray[np.bool_]:
    """Books no older than ``max_age_min`` minutes (the default is illustrative)."""
    return np.asarray(np.asarray(book_age_min, dtype=np.float64) <= max_age_min, dtype=np.bool_)


def stale_study(
    panel: LegPanel, max_age_min: float, min_edge: float, n_boot: int, seed: int
) -> dict[str, Any]:
    """Gaps of the entry rule with and without the age cap.

    ``uncapped`` selects from every leg; ``capped`` passes ``fresh_mask`` to the rule as its
    eligible set, so old books are gone before selection. The gap per contract is
    ``y - price * (1 + fee_rate)``: at the quoted ask for ``gap_uncapped`` and ``gap_capped``,
    and at the fresh ask for ``gap_executable`` (the uncapped entries). Intervals are
    date-clustered percentile bootstraps. ``gap_oracle`` is the mean of
    ``true_p - ask * (1 + fee_rate)`` over the capped entries. The ``stale_*`` and ``fresh_*``
    fields split the uncapped entries by book age and are ``None`` for an empty group.
    ``entries_uncapped`` and ``entries_capped`` hold the selected leg indices.
    """
    rate = panel.config.fee_rate
    y = panel.outcome.astype(np.float64)
    cost = panel.ask * (1.0 + rate)
    fresh_cost = panel.fresh_ask * (1.0 + rate)
    move = (panel.fresh_ask - panel.ask) * (1.0 + rate)
    fresh = fresh_mask(panel.book_age_min, max_age_min)

    uncapped = select_entries(panel.model_p, panel.ask, rate, min_edge)
    capped = select_entries(panel.model_p, panel.ask, rate, min_edge, eligible=fresh)

    def boot(idx: NDArray[np.intp], values: Floats) -> tuple[float, list[float], float, int]:
        b = date_cluster_bootstrap(
            panel.date[idx], values[idx], n_boot=n_boot, alpha=1.0 - CI_LEVEL, seed=seed
        )
        return b.estimate, [b.ci_low, b.ci_high], b.std_error, b.n_clusters

    out: dict[str, Any] = {
        "ci_level": CI_LEVEL,
        "n_legs": int(panel.date.size),
        "n_stale_legs": int((~fresh).sum()),
        "entries_uncapped": uncapped,
        "entries_capped": capped,
    }
    for key, idx, price in (
        ("uncapped", uncapped, cost),
        ("capped", capped, cost),
        ("executable", uncapped, fresh_cost),
    ):
        gap, ci, se, n_dates = boot(idx, y - price)
        out[f"n_{key}"] = int(idx.size)
        out[f"n_dates_{key}"] = n_dates
        out[f"hit_{key}"] = float(y[idx].mean())
        out[f"break_even_{key}"] = float(price[idx].mean())
        out[f"gap_{key}"] = gap
        out[f"gap_{key}_ci"] = ci
        out[f"gap_{key}_se"] = se
        out[f"expected_{key}"] = float((panel.true_p[idx] - price[idx]).mean())
    out["gap_oracle"] = out["expected_capped"]
    out["phantom_uncapped"] = float(move[uncapped].mean())
    out["phantom_capped"] = float(move[capped].mean())

    groups = {"stale": uncapped[~fresh[uncapped]], "fresh": uncapped[fresh[uncapped]]}
    fields = ("hit", "true_p", "break_even", "break_even_fresh", "move", "residual", "residual_ci")
    for name, idx in groups.items():
        out[f"n_{name}_selected"] = int(idx.size)
        if idx.size == 0:
            out.update({f"{name}_{field}": None for field in fields})
            continue
        residual, ci, _, _ = boot(idx, y - panel.true_p)
        values = (
            float(y[idx].mean()),
            float(panel.true_p[idx].mean()),
            float(cost[idx].mean()),
            float(fresh_cost[idx].mean()),
            float(move[idx].mean()),
            residual,
            ci,
        )
        out.update({f"{name}_{field}": v for field, v in zip(fields, values, strict=True)})
    old = np.flatnonzero(~fresh)
    mean_ci = boot(old, move)[:2] if old.size else (None, None)
    out["stale_move_all_legs"], out["stale_move_all_legs_ci"] = mean_ci
    return out
