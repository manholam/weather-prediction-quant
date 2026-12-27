"""The public forecast that the market study compares with prices, pinned in code.

For every event (city and target date) it gives an EMOS and a climatological Gaussian for the
day's maximum at the city's airport, in degrees Celsius. Both are fitted per city on the 365 days
``t-366`` to ``t-2``, with the settings of the forecast skill study, and every input is read from
an as-of store at the moment the target day's forecast became known.

Only the day-ahead forecast file is read. The same-day file is not available at that moment.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import pandas as pd

from weather_pm_quant.forecast.skill import (
    CLIM_HALF_WINDOW,
    GAP_DAYS,
    WINDOW_DAYS,
    fit_targets,
    read_decision_inputs,
    read_decision_times,
)
from weather_pm_quant.ingest.stations import TMAX_FILE, load_station_tmax
from weather_pm_quant.store import Store

# Written out, not imported: the file beside it holds the same-day forecast.
FORECAST_FILE = "openmeteo_airport_dayahead_tmax.parquet"
INPUT_FILES = (TMAX_FILE, FORECAST_FILE)
FORECAST_COLUMNS = ("city", "target_date", "model", "mean_c", "sd_c", "known_at_utc")
MODELS = ("emos", "climatology")
AFTER_THE_FACT = pd.Timestamp("2100-01-01", tz="UTC")


def airport_observations(sample_dir: Path) -> pd.DataFrame:
    """The airport daily maxima; they carry no quality flag, so every row is unflagged."""
    return load_station_tmax(sample_dir / TMAX_FILE).assign(qflag="")


def load_airport_store(store: Store, sample_dir: Path) -> None:
    """Append the airport truth and the DAY-AHEAD forecast to ``store``.

    Raises ``ValueError`` if a forecast row was known later than 12:00 UTC on its target day,
    which no day-ahead row is.
    """
    forecasts = pd.read_parquet(sample_dir / FORECAST_FILE)
    noon = pd.to_datetime(forecasts["target_local_date"], utc=True) + pd.Timedelta(hours=12)
    if not (forecasts["known_at_utc"] < noon).all():
        raise ValueError(f"{FORECAST_FILE} holds rows that are not day-ahead forecasts")
    store.append("observations", airport_observations(sample_dir))
    store.append("forecasts", forecasts)


def frame_from_store(store: Store, events: pd.DataFrame) -> pd.DataFrame:
    """The forecast frame for the ``city, target_date`` pairs of ``events``.

    Raises ``ValueError`` if an event has no day-ahead forecast or lacks any of its 365 training
    days, and ``RuntimeError`` if an EMOS fit does not converge.
    """
    keys = events[["city", "target_date"]].drop_duplicates()
    keys = keys.sort_values(["city", "target_date"]).rename(columns={"target_date": "target"})
    targets = keys.merge(read_decision_times(store), on=["city", "target"], how="left")
    absent = targets[targets["decision_time"].isna()]
    if len(absent):
        raise ValueError(f"no day-ahead forecast for {_names(absent)}")
    inputs = read_decision_inputs(store, targets, WINDOW_DAYS, GAP_DAYS)
    fits = fit_targets(inputs, targets, CLIM_HALF_WINDOW, min_train=WINDOW_DAYS)
    merged = targets.merge(fits, left_on=["city", "target"], right_on=["city", "date"], how="left")
    short = merged[merged["mu_emos"].isna()]
    if len(short):
        raise ValueError(f"fewer than {WINDOW_DAYS} training days for {_names(short)}")
    parts = [
        pd.DataFrame(
            {
                "city": merged["city"],
                "target_date": merged["target"],
                "model": model,
                "mean_c": merged[f"mu_{model}"],
                "sd_c": merged[f"sd_{model}"],
                "known_at_utc": merged["decision_time"],
            }
        )
        for model in MODELS
    ]
    frame = pd.concat(parts, ignore_index=True)
    return frame.sort_values(["city", "target_date", "model"]).reset_index(drop=True)


def _names(rows: pd.DataFrame) -> str:
    pairs = [f"{c} {t}" for c, t in zip(rows["city"], rows["target"], strict=True)]
    return ", ".join(pairs[:5]) + (f" and {len(pairs) - 5} more" if len(pairs) > 5 else "")


def public_forecast(sample_dir: Path, events: pd.DataFrame) -> pd.DataFrame:
    """Build the forecast frame for ``events`` from the airport files in ``sample_dir``."""
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(tmp)
        load_airport_store(store, sample_dir)
        return frame_from_store(store, events)


def frame_sha256(frame: pd.DataFrame) -> str:
    """SHA-256 of the frame's canonical text form.

    Rows are sorted by city, date and model, columns are in ``FORECAST_COLUMNS`` order, numbers
    are written with 12 significant digits and times in UTC. A different SciPy build may move
    the fitted numbers enough to change the hash.
    """
    rows = frame.sort_values(["city", "target_date", "model"])[list(FORECAST_COLUMNS)]
    rows = rows.assign(
        target_date=rows["target_date"].astype(str),
        known_at_utc=rows["known_at_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    text = rows.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
