"""Demo: the gap between hit rate and all-in price, per contract and per dollar.

Two synthetic leg panels, one where the model sees information the market lacks
(``info_sd > 0``) and one where it does not. Entries come from the generic planted-edge rule, and
the gap they realise is compared with its expectation under the panel's true probabilities. All
constants are illustrative.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from weather_pm_quant.backtest.identity import (
    edge_identity,
    hit_rate_sample_size,
    hit_vs_ask_bins,
    per_dollar_decomposition,
)
from weather_pm_quant.companion.strategy import select_entries
from weather_pm_quant.evaluation import date_cluster_bootstrap
from weather_pm_quant.synthetic.legs import LegPanelConfig, generate_legs

if TYPE_CHECKING:
    from weather_pm_quant.companion.registry import CompanionSettings

# Illustrative round numbers.
INFO_SD = {"planted": 0.6, "null": 0.0}
MIN_EDGE = 0.03
N_BINS = 5
EXAMPLE_PI0, EXAMPLE_DELTA = 0.5, 0.05


def _panel(name: str, s: CompanionSettings) -> dict[str, Any]:
    """Identity, decomposition and price bins for one panel's entries."""
    panel = generate_legs(LegPanelConfig(info_sd=INFO_SD[name], seed=s.seed))
    idx = select_entries(panel.model_p, panel.ask, panel.config.fee_rate, MIN_EDGE)
    y = panel.outcome[idx].astype(np.float64)
    ask, fee, dates = panel.ask[idx], panel.fee()[idx], panel.date[idx]
    expected = panel.true_p[idx] - ask - fee
    boot = date_cluster_bootstrap(dates, y - ask - fee, n_boot=s.n_boot, seed=s.seed)
    return {
        "n_legs": int(panel.date.size),
        "n_entries": int(idx.size),
        "n_dates": boot.n_clusters,
        **asdict(edge_identity(y, ask, fee)),
        "gap_ci": [boot.ci_low, boot.ci_high],
        "gap_se": boot.std_error,
        "expected_gap": float(expected.mean()),
        "max_expected_gap_all_legs": float((panel.true_p - panel.ask - panel.fee()).max()),
        **asdict(per_dollar_decomposition(y, ask, fee)),
        "bins": hit_vs_ask_bins(y, ask, N_BINS),
    }


def run(s: CompanionSettings) -> dict[str, Any]:
    """Both panels and the sample-size example."""
    return {
        "n_boot": s.n_boot,
        "info_sd_planted": INFO_SD["planted"],
        "fee_rate": LegPanelConfig().fee_rate,
        "min_edge": MIN_EDGE,
        "example_pi0": EXAMPLE_PI0,
        "example_delta": EXAMPLE_DELTA,
        "sample_size_example": hit_rate_sample_size(EXAMPLE_PI0, EXAMPLE_DELTA),
        **{name: _panel(name, s) for name in INFO_SD},
    }


def plot(res: dict[str, Any], path: Path) -> None:
    """Hit rate against mean ask by price quintile, with the two break-even lines."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)
    grid = np.array([0.0, 1.0])
    for ax, name in zip(axes, ("planted", "null"), strict=True):
        bins = res[name]["bins"]
        x = np.array([b["mean_ask"] for b in bins])
        hit = np.array([b["hit"] for b in bins])
        err = np.array([hit - [b["wilson_lo"] for b in bins], [b["wilson_hi"] for b in bins] - hit])
        ax.plot(grid, grid, color="0.6", linewidth=1, linestyle="--", label="hit = ask")
        ax.plot(
            grid,
            grid * (1.0 + res["fee_rate"]),
            color="C3",
            linewidth=1,
            label=f"hit = ask + {res['fee_rate']:g} ask",
        )
        ax.errorbar(
            x,
            hit,
            yerr=np.maximum(err, 0.0),
            fmt="o",
            color="C0",
            capsize=3,
            label="quintile hit rate, 95% Wilson",
        )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("mean ask in quintile")
        ax.set_title(f"{name} panel, {res[name]['n_entries']} entries", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("hit rate")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
