"""Forecast skill at the three market airports, and what a same-day forecast would fake.

The design and the Diebold-Mariano comparison (EMOS against raw GFS) are those of the forecast
skill study, with the airport daily maxima as truth. The same study is then run a second time
with a DELIBERATE LOOK-AHEAD: the same-day forecast takes the place of the day-ahead one. That
forecast is not available when the decision has to be taken, so the second run measures false
skill, not skill.

No target after ``LAST_SCORED_DATE`` is fitted or scored: the days after it belong to the market
study, which is run first.

``python -m weather_pm_quant.studies.airport_skill``
"""

from __future__ import annotations

import argparse
import json
import tempfile
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from weather_pm_quant.evaluation import diebold_mariano, mean_by_group
from weather_pm_quant.forecast.skill import (
    N_BOOT,
    hac_interval,
    pooled_skill,
    rolling_forecasts,
    standardised_scores,
)
from weather_pm_quant.ingest.sample import sha256_file
from weather_pm_quant.ingest.stations import TMAX_FILE
from weather_pm_quant.store import Store
from weather_pm_quant.studies.public_forecast import (
    INPUT_FILES,
    airport_observations,
    load_airport_store,
)

LAST_SCORED_DATE = date(2026, 8, 23)  # the last day before the market slice
ROBUSTNESS_LAGS = 30
# NOT available at the decision time. Read by load_leaky_same_day_store and nothing else.
LEAKY_SAME_DAY_FILE = "openmeteo_airport_sameday_tmax.parquet"
REPO_ROOT = Path(__file__).resolve().parents[3]


def load_leaky_same_day_store(store: Store, sample_dir: Path) -> None:
    """DELIBERATE LOOK-AHEAD: the airport truth with the same-day forecast as the forecast.

    The rows keep their own ``known_at_utc``, after the target day has ended, so a study that
    takes its decision when this forecast appears decides too late without noticing.
    """
    store.append("observations", airport_observations(sample_dir))
    store.append("forecasts", pd.read_parquet(sample_dir / LEAKY_SAME_DAY_FILE))


def scored_forecasts(store: Store) -> pd.DataFrame:
    """The skill study's out-of-sample forecasts, up to ``LAST_SCORED_DATE``."""
    return rolling_forecasts(store, last_target=LAST_SCORED_DATE)


def _forecasts(load: Callable[[Store, Path], None], sample_dir: Path) -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(tmp)
        load(store, sample_dir)
        return scored_forecasts(store)


def honest_forecasts(sample_dir: Path) -> pd.DataFrame:
    """``scored_forecasts`` on the committed day-ahead files."""
    return _forecasts(load_airport_store, sample_dir)


def differences_by_date(forecasts: pd.DataFrame) -> tuple[list[date], NDArray[np.float64]]:
    """EMOS minus raw GFS standardised CRPS, one value per date on which every city was scored."""
    scores = standardised_scores(forecasts)
    complete = scores.groupby("date")["city"].transform("nunique") == scores["city"].nunique()
    scores = scores[complete]
    dates, diff = mean_by_group(
        scores["date"].to_numpy(), (scores["emos"] - scores["raw_nwp"]).to_numpy()
    )
    return list(dates), diff


def long_lag_interval(diff: NDArray[np.float64], lags: int = ROBUSTNESS_LAGS) -> dict[str, Any]:
    """The test's interval with many more lags. Added after the result was seen."""
    dm = diebold_mariano(diff, np.zeros(diff.size), lags=lags, hln=True)
    low, high, _ = hac_interval(dm.mean_diff, dm.long_run_variance, dm.n)
    return {"newey_west_lags": lags, "hac_ci_95_mean_diff": [low, high]}


def compare(sample_dir: Path, n_boot: int = N_BOOT) -> dict[str, Any]:
    """The honest study, the look-ahead run on the same city-days, and the false skill."""
    honest = honest_forecasts(sample_dir)
    leaky = _forecasts(load_leaky_same_day_store, sample_dir)
    shared = honest[["city", "date"]].merge(leaky[["city", "date"]], on=["city", "date"])
    study = pooled_skill(honest.merge(shared, on=["city", "date"]), n_boot=n_boot)
    ahead = pooled_skill(leaky.merge(shared, on=["city", "date"]), n_boot=n_boot)
    study["design"] |= {
        "truth": "airport daily maximum from METAR reports",
        "quality_flagged_observations": "none: the airport file carries no flag",
    }
    crps = study["pooled_standardised_crps"]
    _, diff = differences_by_date(honest.merge(shared, on=["city", "date"]))
    return {
        "added_after_the_fact": long_lag_interval(diff),
        "last_scored_date_allowed": str(LAST_SCORED_DATE),
        "inputs": {
            "honest": list(INPUT_FILES),
            "look_ahead": [TMAX_FILE, LEAKY_SAME_DAY_FILE],
        },
        "input_sha256": {
            name: sha256_file(sample_dir / name) for name in (*INPUT_FILES, LEAKY_SAME_DAY_FILE)
        },
        "honest": study,
        "look_ahead": {
            "label": "deliberate leak, descriptive: the same-day forecast replaces the day-ahead",
            **{k: ahead[k] for k in ("pooled_standardised_crps", "crpss", "sample")},
        },
        "false_skill_from_look_ahead": {
            "definition": "1 - pooled CRPS with look-ahead / honest pooled CRPS, same city-days",
            **{m: 1.0 - ahead["pooled_standardised_crps"][m] / crps[m] for m in crps},
        },
    }


def run(sample_dir: Path, out_path: Path, n_boot: int = N_BOOT) -> dict[str, Any]:
    """Run the comparison on the committed airport files and write it as JSON."""
    result = compare(sample_dir, n_boot=n_boot)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Forecast skill at the market airports.")
    ap.add_argument("--sample-dir", type=Path, default=REPO_ROOT / "data" / "sample")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "airport_skill.json")
    args = ap.parse_args(argv)
    run(args.sample_dir, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
