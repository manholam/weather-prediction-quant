"""Rolling out-of-sample forecast skill of three Gaussian models, pooled across cities.

Models, all day-ahead and predicting the daily maximum temperature:

* ``climatology``: day-of-year mean and sd from the training window;
* ``raw_nwp``: the NWP value as the mean, with ``sigma`` the root-mean-square error of the raw NWP
  over the training window (the maximum-likelihood constant spread);
* ``emos``: Gaussian EMOS, ``N(a + b * nwp, c)``, fitted by minimum CRPS on the training window.

For each city and target day ``t`` every model is fitted on the ``window`` days that end
``gap + 1`` days before ``t``, then scores day ``t`` only. The decision for day ``t`` is taken
at the moment the public forecast for ``t`` becomes known: the ``known_at_utc`` of the first
version of that forecast row. Every forecast and observation used to fit and predict is read from
the as-of store at that instant (``known_at_utc <= decision time``; the publication times are
assumed, see ``docs/sources.md``). The truth used to score is read afterwards, by
``read_scoring_truth``. Scores are CRPS divided by the climatological sd for the same
day and window, averaged over cities per date, and compared with one Diebold-Mariano test.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from weather_pm_quant.evaluation import (
    date_cluster_bootstrap,
    diebold_mariano,
    hln_factor,
    mean_by_group,
    standardised_crps_gaussian,
)
from weather_pm_quant.forecast.climatology import climatology
from weather_pm_quant.forecast.emos import fit_emos
from weather_pm_quant.ingest.sample import load_sample
from weather_pm_quant.store import Store

WINDOW_DAYS = 365
GAP_DAYS = 1
CLIM_HALF_WINDOW = 15
MIN_TRAIN = 300
N_BOOT = 2000
SEED = 20261026
MODELS = ("climatology", "raw_nwp", "emos")
_PARAMETERS = [f"{p}_{m}" for m in MODELS for p in ("mu", "sd")]

_AFTER_THE_FACT = datetime(9999, 1, 1, tzinfo=UTC)


def read_decision_times(store: Store) -> pd.DataFrame:
    """``(city, target, decision_time)``: when each day's forecast first became known.

    Only the publication times are taken from this read of every forecast version; the values
    used at a decision time come from the as-of reads.
    """
    rows = store.as_of("forecasts", _AFTER_THE_FACT)
    first = rows.groupby(["city", "target_local_date"]).agg({"known_at_utc": "min"}).reset_index()
    first = first.rename(columns={"target_local_date": "target", "known_at_utc": "decision_time"})
    return first.assign(decision_time=pd.to_datetime(first["decision_time"], utc=True))


def _truth_values(rows: pd.DataFrame) -> pd.DataFrame:
    """Observation versions without quality-flagged or missing values, with ``date`` and ``y``."""
    flagged = rows["qflag"].fillna("").astype(str).str.strip() != ""
    out = rows.loc[~flagged].rename(columns={"local_date": "date", "tmax_c": "y"})
    return out.dropna(subset=["y"])


def read_scoring_truth(store: Store) -> pd.DataFrame:
    """Truth ``(city, date, y)`` FOR SCORING ONLY: the latest version of every observation.

    This read is made after the fact, so it must never feed a fit or a prediction.
    """
    rows = store.as_of("observations", _AFTER_THE_FACT, ["city", "local_date"])
    truth = _truth_values(rows)[["city", "date", "y"]]
    return truth.sort_values(["city", "date"]).reset_index(drop=True)


def _events(
    targets: pd.DataFrame, date_column: str, first_offset: int, last_offset: int
) -> pd.DataFrame:
    """One as-of lookup per target and day ``target + offset``, for offsets in the closed range."""
    offsets = range(first_offset, last_offset + 1)
    out = targets.loc[targets.index.repeat(len(offsets))].reset_index(drop=True)
    days = [t + timedelta(days=k) for t in targets["target"] for k in offsets]
    out[date_column] = days
    return out


def read_decision_inputs(
    store: Store, targets: pd.DataFrame, window: int, gap: int
) -> pd.DataFrame:
    """What was known about each target's inputs at its decision time.

    ``targets`` has columns ``city, target, decision_time``. One as-of join per table looks up,
    for every target, the training observations and forecasts of the ``window`` days that end
    ``gap + 1`` days before it, and the forecast for the target day itself. Returns rows
    ``(city, target, date, nwp, y)``; ``y`` is null on the target day, and a day without a
    visible forecast (or, in the window, a visible unflagged observation) is absent.
    """
    lo, hi = -(gap + window), -(1 + gap)
    obs = store.asof_join(
        _events(targets, "local_date", lo, hi),
        "observations",
        ["city", "local_date"],
        "decision_time",
    )
    fc_events = pd.concat(
        [
            _events(targets, "target_local_date", lo, hi),
            _events(targets, "target_local_date", 0, 0),
        ],
        ignore_index=True,
    )
    fc = store.asof_join(fc_events, "forecasts", ["city", "target_local_date"], "decision_time")
    obs = _truth_values(obs)[["city", "target", "date", "y"]]
    fc = fc.rename(columns={"target_local_date": "date", "tmax_c": "nwp"})
    fc = fc.dropna(subset=["nwp"])[["city", "target", "date", "nwp"]]
    out = fc.merge(obs, on=["city", "target", "date"], how="outer")
    return out.sort_values(["city", "target", "date"]).reset_index(drop=True)


def fit_targets(
    inputs: pd.DataFrame, targets: pd.DataFrame, half_window: int, min_train: int
) -> pd.DataFrame:
    """Fit every model for each target on its rows of ``read_decision_inputs``.

    ``targets`` has columns ``city, target``. A target with no visible forecast of its own, or
    fewer than ``min_train`` training days with both truth and NWP, gets no row. No truth for a
    target day is read here. Returns ``city, date, nwp`` and ``mu_*`` / ``sd_*`` for each model.
    """
    # Plain arrays and one slice per city-target: much faster than filtering frames.
    days = inputs["date"].to_numpy()
    nwp = inputs["nwp"].to_numpy(dtype=float)
    obs = inputs["y"].to_numpy(dtype=float)
    slices = inputs.groupby(["city", "target"], sort=False).indices
    out = []
    for city, t in zip(targets["city"], targets["target"], strict=True):
        i = slices.get((city, t))
        if i is None:
            continue
        here = days[i] == t
        x_here = nwp[i][here]
        seen = ~here & ~np.isnan(obs[i])
        both = seen & ~np.isnan(nwp[i])
        if x_here.size == 0 or int(both.sum()) < min_train:
            continue
        c_mean, c_sd = climatology(list(days[i][seen]), obs[i][seen], [t], half_window=half_window)
        b_x, b_y = nwp[i][both], obs[i][both]
        x_t = float(x_here[0])
        fit = fit_emos(b_x, b_y)
        if not fit.converged:
            raise RuntimeError(f"EMOS fit did not converge for {city} on {t}")
        mu_e, sd_e = fit.predict(np.array([x_t]))
        rmse = float(np.sqrt(np.mean((b_y - b_x) ** 2)))
        out.append((city, t, x_t, c_mean[0], c_sd[0], x_t, rmse, mu_e[0], sd_e[0]))
    return pd.DataFrame(out, columns=["city", "date", "nwp", *_PARAMETERS])


def rolling_forecasts(
    store: Store,
    window: int = WINDOW_DAYS,
    gap: int = GAP_DAYS,
    half_window: int = CLIM_HALF_WINDOW,
    min_train: int = MIN_TRAIN,
    last_target: date | None = None,
) -> pd.DataFrame:
    """Out-of-sample Gaussian forecasts of every model for every scorable city-day.

    ``store`` holds ``observations`` and ``forecasts``. A target day is scored when it has a
    scoring truth value and a forecast, its training window lies inside the truth record (so no
    fit day is ever scored) and holds at least ``min_train`` days with both truth and NWP
    visible at the decision time, and it is not after ``last_target``. Returns one row per city
    and day with the observation ``y``, the NWP ``nwp`` and ``mu_*`` / ``sd_*`` for each model.
    """
    truth = read_scoring_truth(store)
    first_truth = truth.groupby("city")["date"].transform("min")
    in_record = [
        t - timedelta(days=gap + window) >= f and (last_target is None or t <= last_target)
        for t, f in zip(truth["date"], first_truth, strict=True)
    ]
    scorable = truth.loc[in_record].rename(columns={"date": "target"})
    # A day with no forecast has no decision time, so the inner join leaves it out.
    scorable = scorable.merge(read_decision_times(store), on=["city", "target"])
    targets = scorable[["city", "target", "decision_time"]]
    inputs = read_decision_inputs(store, targets, window, gap)
    fits = fit_targets(inputs, targets, half_window, min_train)
    out = fits.merge(
        scorable[["city", "target", "y"]].rename(columns={"target": "date"}), on=["city", "date"]
    )
    return out[["city", "date", "y", "nwp", *_PARAMETERS]]


def standardised_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Per city-day CRPS of each model divided by that day's climatological sd."""
    out = frame[["city", "date"]].copy()
    sig = frame["sd_climatology"].to_numpy()
    for m in MODELS:
        out[m] = standardised_crps_gaussian(
            frame[f"mu_{m}"].to_numpy(), frame[f"sd_{m}"].to_numpy(), frame["y"].to_numpy(), sig
        )
    return out


def newey_west_lags(n: int) -> int:
    """Newey-West rule-of-thumb bandwidth ``floor(4 * (n / 100) ** (2 / 9))``."""
    return math.floor(float(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def hac_interval(
    mean_diff: float, long_run_variance: float, n: int, level: float = 0.95
) -> tuple[float, float, float]:
    """Newey-West interval for a mean loss difference, consistent with the DM test.

    The standard error is ``sqrt(V / n) / h`` with ``V`` the long-run variance and ``h`` the
    Harvey-Leybourne-Newbold factor, so the interval excludes zero exactly when the HLN-corrected
    Diebold-Mariano test rejects at ``1 - level``; the multiplier is a Student-t quantile with
    ``n - 1`` degrees of freedom. Returns ``(low, high, standard_error)``.
    """
    se = float(np.sqrt(long_run_variance / n) / hln_factor(n))
    q = float(stats.t.ppf(0.5 + level / 2.0, df=n - 1))
    return mean_diff - q * se, mean_diff + q * se, se


def pooled_skill(frame: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Pooled standardised CRPS of the three models and the single EMOS-vs-raw DM test."""
    scores = standardised_scores(frame)
    n_cities = scores["city"].nunique()
    complete = scores.groupby("date")["city"].transform("nunique") == n_cities
    scores = scores[complete].sort_values(["date", "city"]).reset_index(drop=True)
    dates = scores["date"].to_numpy()
    per_date = {m: mean_by_group(dates, scores[m].to_numpy()) for m in MODELS}
    n = len(per_date["emos"][0])
    lags = newey_west_lags(n)
    dm = diebold_mariano(
        per_date["emos"][1], per_date["raw_nwp"][1], horizon=1, lags=lags, hln=True
    )
    diff_rows = scores[["emos", "raw_nwp"]].to_numpy()
    boot = date_cluster_bootstrap(
        dates,
        diff_rows,
        statistic=lambda v: float(np.mean(v[:, 0] - v[:, 1])),
        n_boot=n_boot,
        seed=seed,
    )
    hac_lo, hac_hi, hac_se = hac_interval(dm.mean_diff, dm.long_run_variance, n)
    d0, d1 = min(dates), max(dates)
    pooled = {m: float(per_date[m][1].mean()) for m in MODELS}
    return {
        "pooled_standardised_crps": pooled,
        "crpss": {
            "definition": "1 - CRPS_EMOS / CRPS_reference, ratio of pooled standardised means",
            "emos_vs_raw_nwp": 1.0 - pooled["emos"] / pooled["raw_nwp"],
            "emos_vs_climatology": 1.0 - pooled["emos"] / pooled["climatology"],
        },
        "dm_test": {
            "comparison": "emos_vs_raw_nwp",
            "loss": "pooled standardised CRPS, mean over cities per date",
            "statistic": dm.statistic,
            "p_value": dm.p_value,
            "two_sided": True,
            "mean_diff_emos_minus_raw": dm.mean_diff,
            "n_dates": dm.n,
            "horizon": dm.horizon,
            "newey_west_lags": dm.lags,
            "lag_rule": "floor(4 * (n / 100) ** (2 / 9))",
            "hln_correction": dm.hln,
            "hac_se_mean_diff": hac_se,
            "hac_ci_95_mean_diff": [hac_lo, hac_hi],
            "hac_ci": "Newey-West (same lags as the test), HLN-scaled, Student-t quantile",
            "bootstrap_ci_95_mean_diff": [boot.ci_low, boot.ci_high],
            "bootstrap_se_mean_diff": boot.std_error,
            "bootstrap": "date-clustered percentile (independent dates, no serial correlation)",
            "bootstrap_replicates": n_boot,
            "bootstrap_seed": seed,
        },
        "sample": {
            "cities": sorted(scores["city"].unique()),
            "first_scored_date": str(d0),
            "last_scored_date": str(d1),
            "n_scored_dates": n,
            "n_city_days": len(scores),
        },
        "design": {
            "training_window_days": WINDOW_DAYS,
            "training_gap_days": GAP_DAYS,
            "climatology": f"day-of-year mean and sd, +/-{CLIM_HALF_WINDOW} days, training window",
            "raw_nwp": "N(nwp, rmse^2), rmse of the raw error over the training window",
            "emos": "N(a + b * nwp, c), minimum mean CRPS over the training window",
            "standardisation": "CRPS / climatological sd of the same day and training window",
            "quality_flagged_observations": "dropped",
            "information": "as-of read when the target forecast became known; truth read after",
        },
    }


def run(sample_dir: Path, out_path: Path, n_boot: int = N_BOOT) -> dict[str, Any]:
    """Compute the pooled skill from the committed sample and write it as JSON.

    The sample is loaded into a temporary as-of store, which the study reads.
    """
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(tmp)
        load_sample(store, sample_dir)
        result = pooled_skill(rolling_forecasts(store), n_boot=n_boot)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description="Pooled out-of-sample forecast skill.")
    ap.add_argument("--sample-dir", type=Path, default=root / "data" / "sample")
    ap.add_argument("--out", type=Path, default=root / "reports" / "forecast_skill.json")
    args = ap.parse_args(argv)
    res = run(args.sample_dir, args.out)
    print(json.dumps(res["pooled_standardised_crps"], indent=2))
    print(json.dumps({k: res["dm_test"][k] for k in ("statistic", "p_value")}, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
