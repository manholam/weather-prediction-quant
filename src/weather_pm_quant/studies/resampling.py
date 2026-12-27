"""Resampling and multiple testing on real airport temperatures and GFS day-ahead forecasts.

FIXED DESIGN (written before any statistic was computed on these data).

Data. The daily maximum from METAR reports (``metar_tmax.parquet``) and the GFS day-ahead
forecast (``openmeteo_airport_dayahead_tmax.parquet``) of three airports. Only local dates
before ``HOLDOUT_START`` are used. The error of a city-day is observed minus forecast, in
degrees Celsius. No market data are read.

1. Placebo with whole dates. A row is one city, date and offset k in {-2, -1, 0, 1, 2} degrees;
   its value is 1 if the observed maximum exceeded forecast + k, else 0. Rows of one date share
   the weather, so they are correlated. 400 times, half of the dates are drawn for one arm and
   the rest form the other. No effect exists, by construction. Reported: the share of p <= 0.05
   with a Wilson interval, for (a) ``entry_shuffle_test`` on rows and (b)
   ``cluster_label_test`` on dates. 99 rearrangements each. Test (b) repeats the way the arms
   were assigned, so it holds its level by construction; the finding is the rate of (a).
2. Serial dependence. The same rows, but half of the 7-day calendar weeks are drawn for one
   arm. ``cluster_label_test`` is run with dates as clusters and with weeks as clusters. The
   week version holds its level by construction; whether shuffling single dates is enough is
   the question, and it may turn out to be.
   The Wilson intervals in 1 and 2 cover the random assignment only: the weather is fixed.
3. Power. For a per-date score difference series passed by the caller, every contiguous block
   of a given length is tested with Diebold-Mariano (Newey-West lags by the rule of thumb,
   small-sample correction, two-sided, 0.05). Reported: the share of blocks that reject, and
   the number of non-overlapping blocks of that length. Blocks overlap, so the share has no
   interval. A block with no variation counts as not rejecting. The difference over the full
   sample is itself an estimate, not a known effect. Without a series nothing is reported.
4. Weekday family: does the error at an airport differ on one weekday from the other six?
   3 cities x 7 weekdays = 21 two-sided tests. For city c and weekday w, with D = 1 on that
   weekday, the Diebold-Mariano test (lags and correction as in 3) is run on
   ``(D - mean D) * (error - mean error)``, whose mean is ``p (1 - p)`` times the difference
   "weekday minus others", p being the weekday's share of dates. Lags count rows; a missing
   date is not filled. Raw p, Benjamini-Hochberg and Holm, each at 0.05. The seven contrasts of
   a city are negatively dependent: Holm's guarantee holds, Benjamini-Hochberg's is not proven
   for that case. A broader weekday family had been explored on related data while choosing
   data for this repo, so these 21 tests are not a first look.

Whatever comes out is reported.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import date
from itertools import pairwise
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from weather_pm_quant.evaluation import (
    benjamini_hochberg,
    cluster_label_test,
    diebold_mariano,
    entry_shuffle_test,
    holm_bonferroni,
    wilson_interval,
)
from weather_pm_quant.forecast.skill import newey_west_lags
from weather_pm_quant.ingest.airports import DAY_AHEAD_FILE
from weather_pm_quant.ingest.stations import TMAX_FILE, load_station_tmax
from weather_pm_quant.jsonsafe import clean_json

HOLDOUT_START = date(2026, 8, 24)  # local dates from here on are never used
OFFSETS = (-2, -1, 0, 1, 2)  # degrees Celsius around the forecast
ALPHA = 0.05
N_SIM, N_PERM = 400, 99
LENGTHS = (60, 120, 250, 500)
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
SEED = 20261227

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


def load_panel(sample_dir: Path) -> pd.DataFrame:
    """One row per city and local date before ``HOLDOUT_START``: ``city, local_date, error_c``."""
    observed = load_station_tmax(sample_dir / TMAX_FILE)
    observed = observed[observed["local_date"] < HOLDOUT_START]
    forecast = pd.read_parquet(sample_dir / DAY_AHEAD_FILE).rename(
        columns={"target_local_date": "local_date"}
    )
    forecast = forecast[forecast["local_date"] < HOLDOUT_START]
    both = observed.merge(
        forecast[["city", "local_date", "tmax_c"]],
        on=["city", "local_date"],
        suffixes=("_observed", "_forecast"),
        validate="one_to_one",
    )
    # Both inputs have one decimal; rounding removes the binary noise of the difference.
    both["error_c"] = (both["tmax_c_observed"] - both["tmax_c_forecast"]).round(6)
    both = both.sort_values(["city", "local_date"]).reset_index(drop=True)
    return both[["city", "local_date", "error_c"]]


def threshold_rows(panel: pd.DataFrame) -> tuple[Floats, Ints]:
    """One 0/1 row per city-date and offset, with the date as a day number."""
    error = panel["error_c"].to_numpy(dtype=np.float64)
    values = (error[:, None] > np.array(OFFSETS)).astype(np.float64).ravel()
    days = np.array([d.toordinal() for d in panel["local_date"]], dtype=np.int64)
    return values, np.repeat(days, len(OFFSETS))


def _rates(
    values: Floats,
    assigned: Ints,
    tests: dict[str, Callable[[Floats, Ints, int], float]],
    n_sim: int,
    seed: int,
    part: int,
) -> dict[str, Any]:
    """Draw half of the ``assigned`` units for arm 1, ``n_sim`` times, and count rejections."""
    units, index = np.unique(assigned, return_inverse=True)
    hits = dict.fromkeys(tests, 0)
    for i in range(n_sim):
        rng = np.random.default_rng([seed, part, i])
        arm = (rng.permutation(units.size) < units.size // 2)[index].astype(np.int64)
        test_seed = int(np.random.default_rng([seed, part, i, 1]).integers(2**63))
        for name, test in tests.items():
            hits[name] += test(values, arm, test_seed) <= ALPHA
    return {
        name: {"rate": int(k) / n_sim, "ci": wilson_interval(int(k), n_sim)}
        for name, k in hits.items()
    }


def _by_cluster(cluster: Ints, n_perm: int) -> Callable[[Floats, Ints, int], float]:
    def test(values: Floats, arm: Ints, seed: int) -> float:
        return cluster_label_test(values, arm, cluster, n_perm=n_perm, seed=seed).p_value

    return test


def placebo(
    values: Floats, day: Ints, n_sim: int = N_SIM, n_perm: int = N_PERM, seed: int = SEED
) -> dict[str, Any]:
    """Part 1: arms drawn by whole dates; the row shuffle against the date shuffle."""

    def rows(v: Floats, arm: Ints, test_seed: int) -> float:
        return entry_shuffle_test(v, arm, n_perm=n_perm, seed=test_seed).p_value

    tests = {"entry_shuffle": rows, "date_shuffle": _by_cluster(day, n_perm)}
    return {
        "n_sim": n_sim,
        "n_perm": n_perm,
        "n_dates": int(np.unique(day).size),
        "n_rows": int(values.size),
        **_rates(values, day, tests, n_sim, seed, 1),
    }


def week_placebo(
    values: Floats, day: Ints, n_sim: int = N_SIM, n_perm: int = N_PERM, seed: int = SEED
) -> dict[str, Any]:
    """Part 2: arms drawn by whole calendar weeks; the date shuffle against the week shuffle."""
    week = (day - day.min()) // 7
    tests = {
        "date_shuffle": _by_cluster(day, n_perm),
        "week_shuffle": _by_cluster(week, n_perm),
    }
    return {
        "n_sim": n_sim,
        "n_perm": n_perm,
        "n_weeks": int(np.unique(week).size),
        **_rates(values, week, tests, n_sim, seed, 2),
    }


def _dm_p(series: Floats) -> float | None:
    """Two-sided Diebold-Mariano p-value of "mean zero"; ``None`` if the series does not vary."""
    if np.ptp(series) == 0.0:
        return None
    lags = newey_west_lags(series.size)
    return diebold_mariano(series, np.zeros(series.size), lags=lags, hln=True).p_value


def power_by_length(
    score_diff: ArrayLike,
    dates: Sequence[date],
    lengths: Sequence[int] = LENGTHS,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Share of contiguous blocks of each length in which Diebold-Mariano rejects.

    ``score_diff`` holds one score difference (model A minus model B) per date of ``dates``,
    which must increase and lie before ``HOLDOUT_START``. A missing date is not filled.
    """
    d = np.asarray(score_diff, dtype=np.float64)
    if d.ndim != 1 or not np.isfinite(d).all():
        raise ValueError("score_diff must be a finite 1-D series")
    if len(dates) != d.size or any(a >= b for a, b in pairwise(dates)):
        raise ValueError("dates must match score_diff one to one and increase")
    if d.size and dates[-1] >= HOLDOUT_START:
        raise ValueError(f"no date from {HOLDOUT_START.isoformat()} on may be used")
    if not lengths or min(lengths) < 3 or max(lengths) > d.size:
        raise ValueError("each length must lie between 3 and the length of the series")
    shares, blocks = [], []
    for length in lengths:
        ps = [_dm_p(d[i : i + length]) for i in range(d.size - length + 1)]
        shares.append(sum(p is not None and p <= alpha for p in ps) / len(ps))
        blocks.append(len(ps))
    return {
        "n_dates": int(d.size),
        "full_mean_diff": float(d.mean()),
        "lengths": list(lengths),
        "share_rejecting": shares,
        "n_blocks": blocks,
        "n_non_overlapping": [d.size // length for length in lengths],
    }


def weekday_family(panel: pd.DataFrame) -> dict[str, Any]:
    """Part 4: every city and weekday, that weekday's error against the other six."""
    tests: list[dict[str, Any]] = []
    for city, rows in panel.groupby("city", sort=True):
        rows = rows.sort_values("local_date")
        error = rows["error_c"].to_numpy(dtype=np.float64)
        weekday = np.array([d.weekday() for d in rows["local_date"]])
        for w, name in enumerate(WEEKDAYS):
            flag = (weekday == w).astype(np.float64)
            p = _dm_p((flag - flag.mean()) * (error - error.mean()))
            tests.append(
                {
                    "city": str(city),
                    "weekday": name,
                    "n_dates": int(error.size),
                    "diff_c": float(error[flag == 1].mean() - error[flag == 0].mean()),
                    "p_value": 1.0 if p is None else p,
                }
            )
    p_values = np.array([t["p_value"] for t in tests])
    masks = {
        "raw": p_values <= ALPHA,
        "bh": benjamini_hochberg(p_values, q=ALPHA),
        "holm": holm_bonferroni(p_values, ALPHA),
    }
    for name, mask in masks.items():
        for test, rejected in zip(tests, mask, strict=True):
            test[f"rejected_{name}"] = bool(rejected)
    return {
        "alpha": ALPHA,
        "n_tests": len(tests),
        **{f"n_{name}": int(mask.sum()) for name, mask in masks.items()},
        "tests": tests,
    }


def run(
    sample_dir: Path,
    score_diff: ArrayLike | None = None,
    score_dates: Sequence[date] | None = None,
    n_sim: int = N_SIM,
    n_perm: int = N_PERM,
    seed: int = SEED,
) -> dict[str, Any]:
    """Every part of the study as a JSON-ready dictionary.

    ``power`` needs ``score_diff`` and its ``score_dates``.
    """
    if (score_diff is None) != (score_dates is None):
        raise ValueError("score_diff and score_dates go together")
    panel = load_panel(sample_dir)
    values, day = threshold_rows(panel)
    result = {
        "sample": {
            "holdout_start": HOLDOUT_START.isoformat(),
            "first_date": min(panel["local_date"]).isoformat(),
            "last_date": max(panel["local_date"]).isoformat(),
            "n_city_days": len(panel),
        },
        "placebo": placebo(values, day, n_sim, n_perm, seed),
        "weeks": week_placebo(values, day, n_sim, n_perm, seed),
        "power": (
            None
            if score_diff is None or score_dates is None
            else power_by_length(score_diff, score_dates)
        ),
        "weekday": weekday_family(panel),
    }
    out: dict[str, Any] = clean_json(result)
    return out


def plot(res: dict[str, Any], path: Path) -> None:
    """False-positive rates, the weekday p-values and, if present, the power by length."""
    power = res["power"]
    n_panels = 2 if power is None else 3
    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4))

    ax = axes[0]
    bars = (
        ("placebo", "entry_shuffle", "dates assigned\nrow shuffle"),
        ("placebo", "date_shuffle", "dates assigned\ndate shuffle"),
        ("weeks", "date_shuffle", "weeks assigned\ndate shuffle"),
        ("weeks", "week_shuffle", "weeks assigned\nweek shuffle"),
    )
    for i, (part, name, _) in enumerate(bars):
        rate, (low, high) = res[part][name]["rate"], res[part][name]["ci"]
        ax.bar(i, rate, color="C3", yerr=[[rate - low], [high - rate]], capsize=4)
    ax.set_xticks(range(len(bars)), [label for *_, label in bars], fontsize=7)
    ax.axhline(ALPHA, color="black", linestyle="--", linewidth=1)
    ax.set_title(f"false-positive rate, {res['placebo']['n_sim']} assignments", fontsize=10)

    ax = axes[1]
    tests = res["weekday"]["tests"]
    p = np.sort([t["p_value"] for t in tests])
    rank = np.arange(1, p.size + 1)
    ax.plot(rank, p, "o", color="C0", label="p-values, sorted")
    ax.plot(rank, ALPHA * rank / p.size, color="C1", label="BH line")
    ax.plot(rank, ALPHA / (p.size - rank + 1), color="C2", label="Holm line")
    ax.set_yscale("log")
    ax.set_xlabel("rank")
    ax.set_title(f"{p.size} weekday tests of the forecast error", fontsize=10)
    ax.legend(fontsize=8)

    if power is not None:
        ax = axes[2]
        ax.plot(power["lengths"], power["share_rejecting"], "o-", color="C0")
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("dates in a block")
        ax.set_title("share of blocks in which DM rejects", fontsize=10)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
