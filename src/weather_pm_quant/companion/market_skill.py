"""Demo: does a recalibrated model add anything to the market price?

Two synthetic leg panels share an overconfident model. In the planted panel the model sees
information the market lacks (``info_sd > 0``); in the null panel it does not. The market
probability ``q_hat`` is the panel's margin-free ``market_p``, never the ask. A logistic blend of
``logit p`` and ``logit q_hat`` and a market-only recalibration of ``logit q_hat`` are fitted
walk-forward, and every statistic is computed on the scored legs with date-clustered intervals.
All constants are illustrative.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from weather_pm_quant.evaluation import date_cluster_bootstrap, reliability_curve
from weather_pm_quant.evaluation.market_skill import (
    Floats,
    brier_gain,
    bss_vs_market,
    logit_clipped,
    reliability_slope,
    walk_forward_recalibration,
)
from weather_pm_quant.synthetic.legs import LegPanelConfig, generate_legs

if TYPE_CHECKING:
    from weather_pm_quant.companion.registry import CompanionSettings

# Illustrative round numbers.
INFO_SD = {"planted": 0.6, "null": 0.0}
OVERCONFIDENCE = 1.5
PURGE_DAYS = 4
REFIT_EVERY_DAYS = 30
MIN_TRAIN = 200
N_BINS = 10


def _panel(name: str, s: CompanionSettings) -> dict[str, Any]:
    """Walk-forward recalibration and scores for one panel."""
    cfg = LegPanelConfig(info_sd=INFO_SD[name], overconfidence=OVERCONFIDENCE, seed=s.seed)
    panel = generate_legs(cfg)
    model_x, market_x = logit_clipped(panel.model_p), logit_clipped(panel.market_p)

    def walk(*columns: Floats) -> Any:
        return walk_forward_recalibration(
            panel.date,
            panel.settle_date,
            panel.outcome,
            np.column_stack(columns),
            purge_days=PURGE_DAYS,
            refit_every_days=REFIT_EVERY_DAYS,
            min_train=MIN_TRAIN,
        )

    blend, market_only = walk(model_x, market_x), walk(market_x)
    scored = blend.scored  # the same rows for both: the training masks do not depend on features
    dates = panel.date[scored]
    y = panel.outcome[scored].astype(np.float64)
    probs = {
        "raw": panel.model_p[scored],
        "recal": blend.p_recal[scored],
        "market": panel.market_p[scored],
    }
    market = probs["market"]

    out: dict[str, Any] = {
        "n_legs": int(panel.date.size),
        "n_scored": int(scored.sum()),
        "n_scored_dates": int(np.unique(dates).size),
        "n_fits": len(blend.windows),
        "first_refit_day": blend.windows[0].refit_date - int(panel.date.min()),
    }

    def add(
        key: str,
        estimate: float,
        values: Floats,
        statistic: Callable[[Floats], float] | None = None,
    ) -> None:
        boot = date_cluster_bootstrap(dates, values, statistic, n_boot=s.n_boot, seed=s.seed)
        out[key] = estimate
        out[f"{key}_ci"] = [boot.ci_low, boot.ci_high]

    gains = {
        "delta_bs": brier_gain(probs["raw"], market, y),
        "gain_vs_market": brier_gain(probs["recal"], market, y),
        "gain_vs_market_recal": brier_gain(probs["recal"], market_only.p_recal[scored], y),
    }
    for key, gain in gains.items():
        add(key, float(gain.mean()), gain)
    add(
        "bss_mkt",
        bss_vs_market(probs["raw"], market, y),
        np.column_stack([probs["raw"], market, y]),
        lambda v: bss_vs_market(v[:, 0], v[:, 1], v[:, 2]),
    )
    for key, p in probs.items():
        add(
            f"slope_{key}",
            reliability_slope(p, y)[1],
            np.column_stack([p, y]),
            lambda v: reliability_slope(v[:, 0], v[:, 1])[1],
        )

    curves = {key: reliability_curve(p, y, N_BINS) for key, p in probs.items()}
    out["reliability"] = {
        key: {"mean_forecast": c.mean_forecast, "obs_frequency": c.obs_frequency}
        for key, c in curves.items()
    }
    return out


def run(s: CompanionSettings) -> dict[str, Any]:
    """Score the planted and the null panel."""
    panels = {name: _panel(name, s) for name in INFO_SD}
    first = panels["planted"]
    return {
        "n_boot": s.n_boot,
        "info_sd_planted": INFO_SD["planted"],
        "overconfidence": OVERCONFIDENCE,
        "purge_days": PURGE_DAYS,
        "refit_every_days": REFIT_EVERY_DAYS,
        "min_train": MIN_TRAIN,
        **{k: first[k] for k in ("n_legs", "n_scored", "n_scored_dates", "n_fits")},
        "first_refit_day": first["first_refit_day"],
        **panels,
    }


def plot(res: dict[str, Any], path: Path) -> None:
    """Reliability on the planted panel, and the blend's Brier gains on both panels."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    left.plot([0, 1], [0, 1], color="0.6", linewidth=1, linestyle="--")
    for key, label, colour, marker in (
        ("raw", "raw model", "C3", "o"),
        ("recal", "recalibrated blend", "C0", "s"),
        ("market", "market", "C2", "^"),
    ):
        curve = res["planted"]["reliability"][key]
        left.plot(
            np.asarray(curve["mean_forecast"], dtype=np.float64),  # empty bins (None) become nan
            np.asarray(curve["obs_frequency"], dtype=np.float64),
            marker=marker,
            color=colour,
            label=label,
        )
    left.set_xlabel("mean forecast in bin")
    left.set_ylabel("observed frequency")
    left.set_title("planted panel, scored legs", fontsize=10)
    left.legend(loc="upper left")

    x = np.arange(2)
    for key, label, colour, shift in (
        ("gain_vs_market", "blend over market", "C0", -0.2),
        ("gain_vs_market_recal", "blend over recalibrated market", "C1", 0.2),
    ):
        est = np.array([res[name][key] for name in ("planted", "null")])
        ci = np.array([res[name][f"{key}_ci"] for name in ("planted", "null")])
        right.bar(x + shift, est, width=0.38, color=colour, label=label)
        right.vlines(x + shift, ci[:, 0], ci[:, 1], color="black", linewidth=1.5)
        for end in (ci[:, 0], ci[:, 1]):
            right.plot(x + shift, end, linestyle="none", marker="_", color="black", markersize=10)
    right.axhline(0.0, color="0.4", linewidth=1)
    right.set_xticks(x, ["planted", "null"])
    right.set_ylabel("Brier gain (positive favours the blend)")
    right.set_title("mean gain, 95% date-clustered interval", fontsize=10)
    right.legend(loc="upper right", fontsize=8)

    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
