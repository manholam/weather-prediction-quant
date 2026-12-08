"""Demo: the planted-edge rule against a market-favourite and a price-matched control.

Two synthetic leg panels. In ``forecast_edge`` the model sees information the market lacks. In
``price_edge`` it does not, and the market underprices favourites (``price_bias < 1``), so a
control that only reads prices can profit. All constants are illustrative.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from weather_pm_quant.backtest.control import (
    favourite_control,
    paired_difference,
    price_matched_control,
)
from weather_pm_quant.companion.strategy import select_entries
from weather_pm_quant.evaluation import date_cluster_bootstrap
from weather_pm_quant.synthetic.legs import LegPanel, LegPanelConfig, generate_legs

if TYPE_CHECKING:
    from weather_pm_quant.companion.registry import CompanionSettings

# Illustrative round numbers.
SCENARIOS = {
    "forecast_edge": {"info_sd": 0.6, "price_bias": 1.0},
    "price_edge": {"info_sd": 0.0, "price_bias": 0.6},
}
N_DAYS = 1000
MIN_EDGE = 0.03
SETS = ("strategy", "favourite", "matched")


def _leg_set(panel: LegPanel, idx: NDArray[np.intp], s: CompanionSettings) -> dict[str, Any]:
    """Realised and expected gap of one set of legs (repeated legs count each time)."""
    ask, fee = panel.ask[idx], panel.fee()[idx]
    y = panel.outcome[idx].astype(np.float64)
    boot = date_cluster_bootstrap(panel.date[idx], y - ask - fee, n_boot=s.n_boot, seed=s.seed)
    return {
        "n": int(idx.size),
        "n_dates": boot.n_clusters,
        "hit": float(y.mean()),
        "break_even": float((ask + fee).mean()),
        "ask": float(ask.mean()),
        "gap": boot.estimate,
        "gap_ci": [boot.ci_low, boot.ci_high],
        "expected_gap": float((panel.true_p[idx] - ask - fee).mean()),
    }


def _scenario(name: str, s: CompanionSettings) -> dict[str, Any]:
    """The strategy, both controls and the paired differences on one panel."""
    planted = SCENARIOS[name]
    cfg = LegPanelConfig(
        n_days=N_DAYS,
        seed=s.seed,
        info_sd=planted["info_sd"],
        price_bias=planted["price_bias"],
    )
    panel = generate_legs(cfg)
    entries = select_entries(panel.model_p, panel.ask, cfg.fee_rate, MIN_EDGE)
    favourite = favourite_control(panel.date, panel.ask, entries)
    matched = price_matched_control(panel.date, panel.ask, entries)
    found = matched >= 0
    sets = {"strategy": entries, "favourite": favourite, "matched": matched[found]}
    out: dict[str, Any] = {**planted, "n_legs": int(panel.date.size)}
    for key, idx in sets.items():
        for field, value in _leg_set(panel, idx, s).items():
            out[f"{key}_{field}"] = value
    for key, control in (("favourite", favourite), ("matched", matched)):
        args = (panel.ask, panel.fee(), entries, control, s.n_boot, s.seed)
        realised = paired_difference(panel.date, panel.outcome, *args)
        expected = paired_difference(panel.date, panel.true_p, *args)
        out[f"diff_{key}"] = realised["diff"]
        out[f"diff_{key}_ci"] = [realised["ci_low"], realised["ci_high"]]
        out[f"diff_{key}_expected"] = expected["diff"]
        out[f"diff_{key}_n_dates"] = int(realised["n_dates"])
    distance = np.abs(panel.ask[entries[found]] - panel.ask[matched[found]])
    out["n_unmatched"] = int((~found).sum())
    out["n_matched_legs"] = int(np.unique(matched[found]).size)
    out["matched_entry_ask"] = float(panel.ask[entries[found]].mean())
    out["matched_abs_ask_distance"] = float(distance.mean())
    out["matched_true_minus_market"] = float((panel.true_p - panel.market_p)[matched[found]].mean())
    out["n_favourite_entries"] = int(np.isin(favourite, entries).sum())
    return out


def run(s: CompanionSettings) -> dict[str, Any]:
    """Both scenarios."""
    cfg = LegPanelConfig()
    return {
        "n_boot": s.n_boot,
        "n_days": N_DAYS,
        "cells_per_day": cfg.cells_per_day,
        "min_edge": MIN_EDGE,
        "fee_rate": cfg.fee_rate,
        "half_spread": cfg.half_spread,
        "tick": cfg.tick,
        **{name: _scenario(name, s) for name in SCENARIOS},
    }


def plot(res: dict[str, Any], path: Path) -> None:
    """Net gap per contract of the three leg sets in each scenario, with expected gaps."""
    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(SCENARIOS), dtype=np.float64)
    width = 0.26
    for k, (key, label) in enumerate(
        zip(SETS, ("strategy", "market favourite", "price-matched"), strict=True)
    ):
        gap = np.array([res[name][f"{key}_gap"] for name in SCENARIOS])
        ci = np.array([res[name][f"{key}_gap_ci"] for name in SCENARIOS])
        err = np.maximum(np.array([gap - ci[:, 0], ci[:, 1] - gap]), 0.0)
        pos = x + (k - 1) * width
        ax.bar(pos, gap, width, yerr=err, capsize=3, color=f"C{k}", label=label)
        ax.plot(
            pos,
            [res[name][f"{key}_expected_gap"] for name in SCENARIOS],
            linestyle="none",
            marker="D",
            markersize=5,
            color="black",
            label="expected gap (planted truth)" if k == 0 else None,
        )
    ax.axhline(0.0, color="0.4", linewidth=1)
    ax.set_xticks(x, list(SCENARIOS))
    ax.set_ylabel("gap per contract: hit rate - ask - fee")
    ax.set_title("Realised gap with 95% date-clustered intervals", fontsize=10)
    ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
