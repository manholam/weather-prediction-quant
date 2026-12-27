"""The figures of the README, the report and the page, drawn from the results files.

Colours are the Okabe-Ito set, which stays apart under the common colour-vision deficiencies.
The background is solid white, so each figure reads the same on a light and a dark page.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from weather_pm_quant.reporting.golden import Results

BLUE, ORANGE, RED, GREY, INK = "#0072B2", "#E69F00", "#D55E00", "#999999", "#222222"
MODEL_LABELS = {"climatology": "climatology", "raw_nwp": "raw GFS", "emos": "calibrated (EMOS)"}


def _axes(n: int, width: float = 4.6, ratios: list[float] | None = None) -> tuple[Figure, Any]:
    fig, axes = plt.subplots(
        1,
        n,
        figsize=(width * n, 3.8),
        squeeze=False,
        gridspec_kw={"width_ratios": ratios} if ratios else None,
    )
    return fig, axes[0]


def _save(fig: Figure, path: Path) -> None:
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.title.set_fontsize(10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def plot_forecast_skill(skill: dict[str, Any], path: Path) -> None:
    """CRPS of the three models, with the deliberate look-ahead run beside the honest one."""
    fig, (ax,) = _axes(1, 7.0)
    honest = skill["honest"]["pooled_standardised_crps"]
    ahead = skill["look_ahead"]["pooled_standardised_crps"]
    models = list(MODEL_LABELS)
    for i, m in enumerate(models):
        # Climatology does not use the forecast, so the leak cannot move it.
        bars = [(honest[m], BLUE, "")] if m == "climatology" else []
        bars = bars or [(honest[m], BLUE, ""), (ahead[m], RED, "///")]
        for j, (value, colour, hatch) in enumerate(bars):
            x = i + (j - (len(bars) - 1) / 2) * 0.38
            ax.bar(x, value, 0.36, color=colour, hatch=hatch, edgecolor="white")
            ax.text(x, value + 0.008, f"{value:.3f}", ha="center", fontsize=8, color=INK)
    ax.bar(0, 0, color=BLUE, label="known at the time")
    ax.bar(0, 0, color=RED, hatch="///", edgecolor="white", label="with deliberate look-ahead")
    ax.set_xticks(range(len(models)), [MODEL_LABELS[m] for m in models])
    ax.set_ylabel("standardised CRPS (lower is better)")
    ax.set_title("Forecast skill at three airports, out of sample")
    ax.legend(fontsize=8, frameon=False)
    _save(fig, path)


def plot_market_comparison(market: dict[str, Any], path: Path) -> None:
    """Brier score of market and forecasts, and the tested difference with its interval."""
    fig, (ax, ax2) = _axes(2, 4.4, [1.5, 1.0])
    brier = market["brier"]
    names = {"market": "market", "emos": "calibrated\nforecast", "climatology": "climatology"}
    colours = {"market": ORANGE, "emos": BLUE, "climatology": GREY}
    for i, key in enumerate(names):
        ax.bar(i, brier[key], color=colours[key])
        ax.text(i, brier[key] + 0.012, f"{brier[key]:.3f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(names)), list(names.values()))
    ax.set_ylabel("Brier score, summed over buckets")
    ax.set_title(f"Lower is better ({market['sample']['n_dates']} dates)")

    test = market["primary_test"]
    diff = test["mean_diff_emos_minus_market"]
    low, high = test["hac_ci_95"]
    ax2.errorbar(
        [0], [diff], yerr=[[diff - low], [high - diff]], fmt="o", color=BLUE, capsize=7, lw=2
    )
    ax2.axhline(0.0, color=INK, linewidth=0.8)
    ax2.set_xlim(-1, 1)
    ax2.set_ylim(min(low, 0.0) - 0.03, max(high, 0.0) + 0.03)
    ax2.set_xticks([0], ["forecast minus market"])
    ax2.text(0.12, diff, f"{diff:+.3f}\n({low:.3f} to {high:.3f})", va="center", fontsize=8)
    ax2.set_title("Above zero: the market was better")
    _save(fig, path)


def plot_false_positives(resampling: dict[str, Any], path: Path) -> None:
    """Rejection rate of a test on a placebo, by the unit assigned and the unit shuffled."""
    fig, (ax,) = _axes(1, 7.0)
    bars = (
        ("placebo", "entry_shuffle", "dates assigned,\nrows shuffled", RED),
        ("placebo", "date_shuffle", "dates assigned,\ndates shuffled", BLUE),
        ("weeks", "date_shuffle", "weeks assigned,\ndates shuffled", RED),
        ("weeks", "week_shuffle", "weeks assigned,\nweeks shuffled", BLUE),
    )
    for i, (part, name, _, colour) in enumerate(bars):
        rate, (low, high) = resampling[part][name]["rate"], resampling[part][name]["ci"]
        ax.bar(i, rate, color=colour, yerr=[[rate - low], [high - rate]], capsize=4)
        ax.text(i, high + 0.008, f"{rate:.1%}", ha="center", fontsize=8)
    ax.set_xticks(range(len(bars)), [label for *_, label, _ in bars], fontsize=8)
    ax.axhline(resampling["weekday"]["alpha"], color=INK, linestyle="--", linewidth=1)
    ax.set_ylabel("share of placebo tests that reject")
    ax.set_title("There is no effect to find; the dashed line is the 5% a test should show")
    _save(fig, path)


def plot_detection(resampling: dict[str, Any], path: Path) -> None:
    """Share of blocks of consecutive dates in which the skill difference is detected."""
    fig, (ax,) = _axes(1, 6.0)
    power = resampling["power"]
    ax.plot(power["lengths"], power["share_rejecting"], "o-", color=BLUE, linewidth=2)
    for length, share in zip(power["lengths"], power["share_rejecting"], strict=True):
        ax.annotate(f"{share:.0%}", (length, share), (8, -12), textcoords="offset points",
                    ha="left", fontsize=8)  # fmt: skip
    ax.set_ylim(0.0, 1.08)
    ax.set_xlim(0, max(power["lengths"]) * 1.15)
    ax.set_xlabel("consecutive dates tested")
    ax.set_ylabel("share of blocks that reject")
    ax.set_title("Detection by length: calibrated forecast against raw GFS")
    _save(fig, path)


def _cents(ax: Axes, x: list[int], y: list[float], colour: str) -> None:
    ax.plot(x, [100.0 * v for v in y], "o-", color=colour, linewidth=2)
    ax.set_ylim(bottom=0.0)


def plot_execution(market: dict[str, Any], path: Path) -> None:
    """Fill cost above the best ask by stake, and the error of an old quote."""
    fig, (ax, ax2) = _axes(2, 4.6)
    cost = market["execution_cost"]
    stakes = list(range(len(cost)))
    _cents(ax, stakes, [r["mean_slippage_same_books"] for r in cost], BLUE)
    ax.set_xticks(
        stakes, [f"${r['stake']:,.0f}\n{r['share_filled']:.0%} fill" for r in cost], fontsize=8
    )
    ax.set_xlabel("spent on one bucket, and share of books that can take it")
    ax.set_ylabel("average price above best ask (cents)")
    ax.set_title("Fill cost (same books at every stake)")

    stale = market["stale_quotes"]
    _cents(ax2, [r["hours_old"] for r in stale], [r["mean_abs_mid_error"] for r in stale], ORANGE)
    ax2.set_xlabel("age of the quote (hours)")
    ax2.set_ylabel("mean absolute error of the mid (cents)")
    ax2.set_title("Stale quotes")
    _save(fig, path)


FIGURES = {
    "forecast_skill.png": ("skill", plot_forecast_skill),
    "market_comparison.png": ("market", plot_market_comparison),
    "false_positives.png": ("resampling", plot_false_positives),
    "detection_by_length.png": ("resampling", plot_detection),
    "execution.png": ("market", plot_execution),
}


def write_figures(results: Results, directory: Path) -> None:
    for name, (source, plot) in FIGURES.items():
        plot(results[source], directory / name)
