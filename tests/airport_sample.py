"""A small hand-made airport sample: three stations, invented temperatures."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from weather_pm_quant.ingest.stations import AIRPORTS, TMAX_COLUMNS

DAY_AHEAD = "openmeteo_airport_dayahead_tmax.parquet"
SAME_DAY = "openmeteo_airport_sameday_tmax.parquet"
TRUTH = "metar_tmax.parquet"
# The hour, UTC, on the target day at which each city's day-ahead forecast is known.
KNOWN_HOUR = {"New York": 6, "Chicago": 6, "London": 0}


def write_airport_sample(directory: Path, first: date, last: date, seed: int = 3) -> None:
    """Write the truth, day-ahead and same-day files for every day of ``[first, last]``."""
    rng = np.random.default_rng(seed)
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    doy = np.array([d.timetuple().tm_yday for d in days])
    truth, ahead, same = [], [], []
    for k, airport in enumerate(AIRPORTS):
        season = 12.0 + 2.0 * k + 9.0 * np.sin(2 * np.pi * (doy - 110) / 365.25)
        y = season + rng.normal(0.0, 3.0, len(days))
        x_ahead = y + 1.0 + rng.normal(0.0, 1.5, len(days))
        x_same = y + rng.normal(0.0, 0.3, len(days))
        for d, obs, a, s in zip(days, y, x_ahead, x_same, strict=True):
            start = datetime.combine(d, time(0), UTC)
            known = start + timedelta(days=1, hours=12)
            truth.append((airport.station, airport.city, d, round(float(obs), 1), known))
            ahead.append((airport.city, d, start + timedelta(hours=KNOWN_HOUR[airport.city]), a))
            same.append((airport.city, d, start + timedelta(days=1, hours=6), s))
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(truth, columns=TMAX_COLUMNS).to_parquet(directory / TRUTH, index=False)
    columns = ["city", "target_local_date", "known_at_utc", "tmax_c"]
    pd.DataFrame(ahead, columns=columns).to_parquet(directory / DAY_AHEAD, index=False)
    pd.DataFrame(same, columns=columns).to_parquet(directory / SAME_DAY, index=False)
