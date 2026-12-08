"""Demo: how much to stake per entry when each order walks a depth ladder.

One synthetic leg panel where the model sees information the market lacks. The realised size curve
is compared with the curve expected under the planted probabilities. All constants are
illustrative.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from weather_pm_quant.backtest.sizing import (
    CI_LEVEL,
    curve_extrema,
    expected_pnl_curve,
    size_curve,
)
from weather_pm_quant.companion.strategy import select_entries
from weather_pm_quant.synthetic.legs import LegPanelConfig, generate_legs

if TYPE_CHECKING:
    from weather_pm_quant.companion.registry import CompanionSettings

# Illustrative round numbers.
INFO_SD = 0.6
MIN_EDGE = 0.03
STAKE_STEP = 5.0
STAKE_MAX = 400.0
LOWER_Q = 0.05


def run(s: CompanionSettings) -> dict[str, Any]:
    """The realised and expected size curves of the entries on one panel."""
    cfg = LegPanelConfig(seed=s.seed, info_sd=INFO_SD)
    panel = generate_legs(cfg)
    entries = select_entries(panel.model_p, panel.ask, cfg.fee_rate, MIN_EDGE)
    stakes = np.arange(0.0, STAKE_MAX + 1e-9, STAKE_STEP)
    ladders = [panel.levels(int(i)) for i in entries]
    curve = size_curve(
        ladders,
        panel.outcome[entries],
        panel.date[entries],
        cfg.fee_rate,
        stakes,
        n_boot=s.n_boot,
        seed=s.seed,
        q=LOWER_Q,
    )
    expected = np.sum(
        [
            expected_pnl_curve(levels, float(p), cfg.fee_rate, stakes)
            for levels, p in zip(ladders, panel.true_p[entries], strict=True)
        ],
        axis=0,
    )
    s_star_true, s0_true = curve_extrema(stakes, expected)
    at_star = int(np.searchsorted(stakes, curve.s_star))
    at_lb = int(np.searchsorted(stakes, curve.s_lb))
    return {
        "n_boot": s.n_boot,
        "n_days": cfg.n_days,
        "cells_per_day": cfg.cells_per_day,
        "info_sd": INFO_SD,
        "min_edge": MIN_EDGE,
        "fee_rate": cfg.fee_rate,
        "n_levels": cfg.n_levels,
        "level_step": cfg.level_step,
        "level_size": cfg.level_size,
        "tick": cfg.tick,
        "stake_step": STAKE_STEP,
        "stake_max": STAKE_MAX,
        "lower_q": LOWER_Q,
        "ci_level": CI_LEVEL,
        "n_entries": int(entries.size),
        "n_dates": int(np.unique(panel.date[entries]).size),
        "s_star": curve.s_star,
        "s_star_ci": list(curve.s_star_ci),
        "s0": curve.s0,
        "s_lb": curve.s_lb,
        "s_star_true": s_star_true,
        "s0_true": s0_true,
        "pnl_at_s_star": float(curve.total_pnl[at_star]),
        "lb_at_s_star": float(curve.lb_curve[at_star]),
        "expected_at_s_star": float(expected[at_star]),
        "pnl_at_s_lb": float(curve.total_pnl[at_lb]),
        "lb_at_s_lb": float(curve.lb_curve[at_lb]),
        "expected_at_s_lb": float(expected[at_lb]),
        "expected_at_s_star_true": float(expected.max()),
        "stakes": stakes,
        "total_pnl": curve.total_pnl,
        "lb_curve": curve.lb_curve,
        "expected_pnl": expected,
    }


def plot(res: dict[str, Any], path: Path) -> None:
    """Total PnL against the stake per entry, with the lower and expected curves."""
    stakes = np.asarray(res["stakes"], dtype=np.float64)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(stakes, res["total_pnl"], color="C0", label="realised total PnL")
    ax.plot(
        stakes,
        res["lb_curve"],
        color="C1",
        label=f"pointwise {res['lower_q']:g} bootstrap quantile",
    )
    ax.plot(
        stakes,
        res["expected_pnl"],
        color="black",
        linestyle="--",
        label="expected (planted truth)",
    )
    for key, label, color in (
        ("s_star", "s*: in-sample maximiser", "C0"),
        ("s0", "s0: realised PnL back to zero", "C3"),
        ("s_lb", "s_lb: maximiser of the lower curve", "C1"),
    ):
        if res[key] is not None:
            ax.axvline(res[key], color=color, linestyle=":", label=f"{label} (${res[key]:g})")
    ax.axhline(0.0, color="0.4", linewidth=1)
    ax.set_xlabel("stake per entry (dollars)")
    ax.set_ylabel("total PnL over all entries (dollars)")
    ax.set_title("Size curve on the depth ladder", fontsize=10)
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
