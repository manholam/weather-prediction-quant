"""Demo: screen many synthetic cells and count what each multiplicity filter lets through.

Each cell has ``n`` entries bought at one ask. A null cell hits with probability ``ask + fee``
(no edge after costs); a planted cell hits ``PLANTED_LIFT`` more often. The filters are applied
cumulatively: raw two-sided p-value, Benjamini-Hochberg, the ``sqrt(2 ln M)`` hurdle with a
positive sign, and a Wilson lower bound above the all-in price. All constants are illustrative.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray
from scipy import stats

from weather_pm_quant.evaluation import (
    benjamini_hochberg,
    empirical_max_null,
    max_stat_fwer,
    max_stat_hurdle,
    wilson_interval,
)

if TYPE_CHECKING:
    from weather_pm_quant.companion.registry import CompanionSettings

# Illustrative round numbers.
N_MIN, N_MAX = 200, 600  # entries per cell, inclusive
ASK_LOW, ASK_HIGH = 0.2, 0.8
FEE_RATE = 0.02
PLANTED_LIFT = 0.10
ALPHA = 0.05
BH_Q = 0.10
WILSON_Z = 1.96

STAGES = ("raw", "bh", "hurdle", "wilson")
STAGE_LABELS = ("raw p < 0.05", "+ BH", "+ hurdle, t > 0", "+ Wilson floor")


def _screen(rng: np.random.Generator, m: int, planted: int) -> NDArray[np.bool_]:
    """One synthetic screen: a ``(stages, m)`` pass mask; the first ``planted`` cells are real."""
    n = rng.integers(N_MIN, N_MAX + 1, size=m)
    ask = rng.uniform(ASK_LOW, ASK_HIGH, size=m)
    cost = ask * (1.0 + FEE_RATE)
    hit = cost.copy()
    hit[:planted] += PLANTED_LIFT
    wins = rng.binomial(n, hit)
    # g = y - ask - fee per entry; its mean and sd(ddof=1) follow from the win count.
    mean = wins / n - cost
    sd = np.sqrt(wins * (n - wins) / (n * (n - 1.0)))
    t = np.divide(mean, sd / np.sqrt(n), out=np.zeros(m), where=sd > 0.0)
    p = 2.0 * stats.norm.sf(np.abs(t))

    raw = p < ALPHA
    bh = raw & benjamini_hochberg(p, BH_Q)
    hurdle = bh & (t > max_stat_hurdle(m))
    floor = hurdle.copy()
    for i in np.flatnonzero(hurdle):
        floor[i] = wilson_interval(int(wins[i]), int(n[i]), WILSON_Z)[0] > cost[i]
    return np.stack([raw, bh, hurdle, floor])


def run(s: CompanionSettings) -> dict[str, Any]:
    """Repeat the screen over ``mult_reps`` seeds and summarise each stage."""
    m, planted, reps = s.mult_cells, s.mult_planted, s.mult_reps
    null_counts = np.empty((reps, len(STAGES)))
    planted_counts = np.empty((reps, len(STAGES)))
    for r in range(reps):
        passed = _screen(np.random.default_rng(s.seed + r), m, planted)
        planted_counts[r] = passed[:, :planted].sum(axis=1)
        null_counts[r] = passed[:, planted:].sum(axis=1)

    any_null = (null_counts > 0).sum(axis=0)
    hurdle = max_stat_hurdle(m)
    max_hits = int((empirical_max_null(m, s.max_null_reps, s.seed) > hurdle).sum())
    kept = planted_counts[:, -1]
    kept_half = 1.96 * float(kept.std(ddof=1)) / float(np.sqrt(reps))
    return {
        "m": m,
        "n_planted": planted,
        "n_reps": reps,
        "max_null_reps": s.max_null_reps,
        "stages": list(STAGES),
        "null_pass_mean": null_counts.mean(axis=0),
        "planted_pass_mean": planted_counts.mean(axis=0),
        "fwer_by_stage": any_null / reps,
        "fwer_final_ci": wilson_interval(int(any_null[-1]), reps),
        "hurdle": hurdle,
        "bonferroni_t": float(stats.norm.isf(ALPHA / (2.0 * m))),
        "fwer_analytic": max_stat_fwer(m),
        "fwer_empirical": max_hits / s.max_null_reps,
        "fwer_empirical_ci": wilson_interval(max_hits, s.max_null_reps),
        "null_pass_raw_mean": null_counts[:, 0].mean(),
        "null_pass_final_mean": null_counts[:, -1].mean(),
        "planted_kept_final_mean": kept.mean(),
        "planted_kept_final_ci": [kept.mean() - kept_half, kept.mean() + kept_half],
    }


def plot(res: dict[str, Any], path: Path) -> None:
    """Mean survivors per stage, null and planted cells, with the hurdle's error rate."""
    x = np.arange(len(res["stages"]))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    series = (
        ("null_pass_mean", f"null cells ({res['m'] - res['n_planted']})", "C3", -0.2),
        ("planted_pass_mean", f"planted cells ({res['n_planted']})", "C0", 0.2),
    )
    for key, label, colour, shift in series:
        bars = ax.bar(x + shift, res[key], width=0.38, color=colour, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, STAGE_LABELS)
    ax.set_ylabel(f"mean cells passing ({res['n_reps']} screens)")
    ax.margins(y=0.1)
    ax.annotate(
        f"hurdle {res['hurdle']:.2f}: P(any |z| above it), {res['m']} independent N(0,1)\n"
        f"= {res['fwer_analytic']:.2f} analytic, {res['fwer_empirical']:.2f} simulated",
        xy=(0.98, 0.72),
        xycoords="axes fraction",
        ha="right",
        fontsize=8,
    )
    ax.legend(loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
