"""The three airport stations and a loader for their daily maxima.

``data/sample/metar_tmax.parquet`` holds the daily maximum temperature from the public METAR
reports at each airport (IEM archive). It was prepared outside this repository and is committed
as values only. This repository does not rebuild it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

TMAX_FILE = "metar_tmax.parquet"
TMAX_COLUMNS = ["station", "city", "local_date", "tmax_c", "known_at_utc"]


@dataclass(frozen=True)
class Airport:
    """One city's airport station."""

    station: str
    city: str
    lat: float
    lon: float
    tz: str


AIRPORTS: tuple[Airport, ...] = (
    Airport("KLGA", "New York", 40.7794, -73.8803, "America/New_York"),
    Airport("KORD", "Chicago", 41.9603, -87.9317, "America/Chicago"),
    Airport("EGLC", "London", 51.5053, 0.0553, "Europe/London"),
)


def load_station_tmax(path: Path) -> pd.DataFrame:
    """Read the daily maxima, one row per station and local date, and check them."""
    df = pd.read_parquet(path)
    if list(df.columns) != TMAX_COLUMNS:
        raise ValueError(f"{path.name}: columns {list(df.columns)}, expected {TMAX_COLUMNS}")
    if df.isna().any(axis=None):
        raise ValueError(f"{path.name}: missing values")
    known = {(a.station, a.city) for a in AIRPORTS}
    if not set(zip(df["station"], df["city"], strict=True)) <= known:
        raise ValueError(f"{path.name}: unknown station or city")
    if df.duplicated(["station", "local_date"]).any():
        raise ValueError(f"{path.name}: repeated station and date")
    if not df["tmax_c"].between(-50.0, 55.0).all():
        raise ValueError(f"{path.name}: temperature out of range")
    # a maximum cannot be known before its day has ended anywhere in these zones
    day_end = pd.to_datetime(df["local_date"], utc=True) + pd.Timedelta(days=1, hours=6)
    if not (df["known_at_utc"] >= day_end).all():
        raise ValueError(f"{path.name}: known_at_utc before the day has ended")
    return df
