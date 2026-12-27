"""When NOAA's GFS files appeared in the public ``noaa-gfs-bdp-pds`` bucket.

For each 00/06/12/18Z cycle the last-modified time of one file is read with a listing request:
the 0.25 degree surface-and-levels file at forecast hour ``FORECAST_HOUR``. The day-ahead
forecast of this repository uses leads of 24 to 29 h, so f030 is one hour past the longest of
them.

A last-modified time is when the stored object was last written. It can be later than first
publication if a file was uploaded again. It times NOAA's own files only: the forecasts used
here come through Open-Meteo, whose extra delay is not measured, so the delay is a lower bound
on when this study could have had a forecast.
"""

from __future__ import annotations

import csv
import time as _time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from weather_pm_quant.ingest.http import Getter, generic_get

BUCKET_URL = "https://noaa-gfs-bdp-pds.s3.amazonaws.com/"
FORECAST_HOUR = 30
WORKERS = 4
_NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def file_key(cycle: datetime) -> str:
    """Object key of the file that is timed for ``cycle``."""
    return f"gfs.{cycle:%Y%m%d}/{cycle:%H}/atmos/gfs.t{cycle:%H}z.pgrb2.0p25.f{FORECAST_HOUR:03d}"


def cycles(start: date, end: date) -> list[datetime]:
    """Every 6-hourly cycle on the dates ``[start, end]``."""
    first = datetime(start.year, start.month, start.day, tzinfo=UTC)
    n = ((end - start).days + 1) * 4
    return [first + timedelta(hours=6 * i) for i in range(n)]


def last_modified(cycle: datetime, *, get: Getter = generic_get) -> datetime | None:
    """Last-modified time of the cycle's file, or ``None`` if the bucket does not list it."""
    key = file_key(cycle)
    root = ET.fromstring(get(BUCKET_URL, {"list-type": "2", "prefix": key}).text)
    if root.tag != f"{_NS}ListBucketResult":
        raise ValueError(f"unexpected bucket response: {root.tag}")
    for item in root.iter(f"{_NS}Contents"):
        if item.findtext(f"{_NS}Key") == key:  # the prefix also matches the .idx file
            stamp = item.findtext(f"{_NS}LastModified")
            assert stamp is not None
            return datetime.fromisoformat(stamp)
    return None


def _read_cache(path: Path) -> dict[datetime, datetime | None]:
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {
            datetime.fromisoformat(c): datetime.fromisoformat(m) if m else None
            for c, m in csv.reader(f)
        }


def fetch_times(
    wanted: list[datetime],
    cache_file: Path,
    *,
    get: Getter = generic_get,
    max_seconds: float = 480.0,
    workers: int = WORKERS,
) -> dict[datetime, datetime | None]:
    """Times for ``wanted`` cycles, resuming from ``cache_file``.

    Stops after ``max_seconds``; cycles not yet asked for are then missing from the result.
    """
    known = _read_cache(cache_file)
    todo = [c for c in wanted if c not in known]
    deadline = _time.monotonic() + max_seconds
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    batch = 10 * workers
    with cache_file.open("a", newline="") as f, ThreadPoolExecutor(workers) as pool:
        writer = csv.writer(f)
        for i in range(0, len(todo), batch):
            if _time.monotonic() >= deadline:
                break
            part = todo[i : i + batch]
            for cycle, stamp in zip(
                part, pool.map(lambda c: last_modified(c, get=get), part), strict=True
            ):
                known[cycle] = stamp
                writer.writerow([cycle.isoformat(), stamp.isoformat() if stamp else ""])
            f.flush()
    return {c: known[c] for c in wanted if c in known}


def times_frame(times: dict[datetime, datetime | None]) -> pd.DataFrame:
    """``cycle_time_utc, last_modified_utc`` for the cycles whose file exists."""
    rows = [(c, m) for c, m in sorted(times.items()) if m is not None]
    df = pd.DataFrame(rows, columns=["cycle_time_utc", "last_modified_utc"])
    for col in df.columns:
        df[col] = pd.to_datetime(df[col], utc=True).dt.as_unit("ms")  # the source has seconds
    return df
