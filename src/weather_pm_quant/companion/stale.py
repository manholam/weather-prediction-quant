"""Demo: the entry rule on a panel with some stale books, with and without an age cap.

One synthetic leg panel where the model sees information the market lacks and a share of books is
old. The same panel with no stale books is the reference. All constants are illustrative.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from weather_pm_quant.backtest.stale import stale_study
from weather_pm_quant.synthetic.legs import LegPanelConfig, generate_legs

if TYPE_CHECKING:
    from weather_pm_quant.companion.registry import CompanionSettings

# Illustrative round numbers.
INFO_SD = 0.6
STALE_FRACTION = 0.2
STALE_DRIFT_SD = 1.2
MAX_AGE_MIN = 30.0
MIN_EDGE = 0.03
AGE_BIN_MIN = 10.0
BARS = ("uncapped", "capped", "executable")


def _study(stale_fraction: float, s: CompanionSettings) -> tuple[dict[str, Any], Any]:
    """The study and the panel for one share of stale books."""
    cfg = LegPanelConfig(
        seed=s.seed,
        info_sd=INFO_SD,
        stale_fraction=stale_fraction,
        stale_drift_sd=STALE_DRIFT_SD,
    )
    panel = generate_legs(cfg)
    res = stale_study(panel, MAX_AGE_MIN, MIN_EDGE, s.n_boot, s.seed)
    del res["entries_uncapped"], res["entries_capped"]
    return res, panel


def run(s: CompanionSettings) -> dict[str, Any]:
    """The study on the panel with stale books, the reference panel and the book ages."""
    res, panel = _study(STALE_FRACTION, s)
    reference, _ = _study(0.0, s)
    cfg, age = panel.config, panel.book_age_min
    old = age > MAX_AGE_MIN
    edges = np.arange(0.0, AGE_BIN_MIN * np.ceil(age.max() / AGE_BIN_MIN) + 1.0, AGE_BIN_MIN)
    return {
        "n_boot": s.n_boot,
        "n_days": cfg.n_days,
        "cells_per_day": cfg.cells_per_day,
        "info_sd": INFO_SD,
        "stale_fraction": STALE_FRACTION,
        "stale_drift_sd": STALE_DRIFT_SD,
        "max_age_min": MAX_AGE_MIN,
        "min_edge": MIN_EDGE,
        "fee_rate": cfg.fee_rate,
        "oldest_kept_min": float(age[~old].max()),
        "youngest_dropped_min": float(age[old].min()),
        "age_bin_edges": edges,
        "age_counts": np.histogram(age, bins=edges)[0],
        **res,
        "reference": reference,
    }


def plot(res: dict[str, Any], path: Path) -> None:
    """Gap per contract of each entry set, and the book ages with the cap."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.5))
    x = np.arange(len(BARS) + 1, dtype=np.float64)
    gap = np.array([res[f"gap_{key}"] for key in BARS])
    ci = np.array([res[f"gap_{key}_ci"] for key in BARS])
    err = np.maximum(np.array([gap - ci[:, 0], ci[:, 1] - gap]), 0.0)
    left.bar(x[:-1], gap, 0.6, yerr=err, capsize=3, color=["C3", "C0", "C1"])
    left.bar(x[-1], res["gap_oracle"], 0.6, color="0.6")
    left.plot(
        x[:-1],
        [res[f"expected_{key}"] for key in BARS],
        linestyle="none",
        marker="D",
        markersize=5,
        color="black",
        label="expected gap (planted truth)",
    )
    left.axhline(0.0, color="0.4", linewidth=1)
    left.set_xticks(
        x,
        [
            "uncapped\n(quoted)",
            "capped\n(quoted)",
            "uncapped\n(fresh price)",
            "capped\nexpected",
        ],
        fontsize=8,
    )
    left.set_ylabel("gap per contract: hit rate - price - fee")
    left.set_title(
        f"Realised gaps with {100 * res['ci_level']:g}% date-clustered intervals", fontsize=10
    )
    left.legend(fontsize=8)

    edges = np.asarray(res["age_bin_edges"], dtype=np.float64)
    right.bar(edges[:-1], res["age_counts"], np.diff(edges), align="edge", color="C0")
    right.axvline(
        res["max_age_min"], color="C3", linestyle="--", label=f"cap ({res['max_age_min']:g} min)"
    )
    right.set_yscale("log")
    right.set_xlabel("book age at the decision (minutes)")
    right.set_ylabel("legs (log scale)")
    right.set_title("Book age", fontsize=10)
    right.legend(fontsize=8)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
