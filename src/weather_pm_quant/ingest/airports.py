"""Build the airport forecast files and GFS file times and add them to the manifest.

``python -m weather_pm_quant.ingest.airports`` writes, for the stations of ``ingest.stations``,

* the GFS day-ahead daily maximum (the rules of ``ingest.openmeteo``);
* the later same-day version of that forecast, which is NOT available at the decision time and
  exists for a look-ahead example only;
* the times at which the GFS files appeared in NOAA's public bucket.

The observed daily maxima of the stations are not built here (see ``ingest.stations``).

Downloads are cached in the gitignored ``data/raw/``, so a rerun resumes. The publication times
need a few thousand small requests: a run stops asking after about eight minutes and says so,
and the next run carries on. Manifest entries of other files are left as they are.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from weather_pm_quant.ingest.gfs_times import (
    BUCKET_URL,
    FORECAST_HOUR,
    cycles,
    fetch_times,
    times_frame,
)
from weather_pm_quant.ingest.http import Getter, generic_get
from weather_pm_quant.ingest.openmeteo import (
    API_URL,
    LEAD,
    MODEL,
    SAME_DAY_LEAD,
    SAME_DAY_VARIABLE,
    VARIABLE,
    City,
    build_forecasts,
    fetch_hourly,
)
from weather_pm_quant.ingest.sample import OPENMETEO_LICENCE, sha256_file
from weather_pm_quant.ingest.stations import AIRPORTS

START = date(2023, 10, 1)
END = date(2026, 10, 15)

DAY_AHEAD_FILE = "openmeteo_airport_dayahead_tmax.parquet"
SAME_DAY_FILE = "openmeteo_airport_sameday_tmax.parquet"
GFS_TIMES_FILE = "gfs_publication_times.parquet"

GFS_TIMES_LICENCE = (
    "NOAA GFS through NOAA Open Data Dissemination: 'open to the public and can be used as "
    "desired'; NOAA requests attribution "
    "(https://registry.opendata.aws/noaa-gfs-bdp-pds/). Only object times are stored."
)


def _write(df: pd.DataFrame, path: Path) -> None:
    df.to_parquet(path, index=False, compression="zstd")


def update_manifest(sample_dir: Path, entries: Sequence[dict[str, Any]]) -> None:
    """Replace the manifest entries with the same ``path`` or add them; keep everything else."""
    path = sample_dir / "MANIFEST.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"files": []}
    new = {e["path"]: e for e in entries}
    files = [new.pop(f["path"], f) for f in manifest["files"]]
    manifest["files"] = files + list(new.values())
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def _entry(
    sample_dir: Path, name: str, url: str, licence: str, rows: int, extra: dict[str, Any]
) -> dict[str, Any]:
    return {
        "path": name,
        "url": url,
        "licence": licence,
        "fetched_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "rows": rows,
        "sha256": sha256_file(sample_dir / name),
        **extra,
    }


def build_airport_forecasts(
    sample_dir: Path,
    raw_dir: Path,
    *,
    get: Getter = generic_get,
    pause_s: float = 1.0,
    start: date = START,
    end: date = END,
) -> list[dict[str, Any]]:
    """Write the day-ahead and same-day forecast files; return their manifest entries."""
    versions = (
        (DAY_AHEAD_FILE, VARIABLE, LEAD, True, "dayahead"),
        (SAME_DAY_FILE, SAME_DAY_VARIABLE, SAME_DAY_LEAD, False, "sameday"),
    )
    entries: list[dict[str, Any]] = []
    for name, variable, lead, at_decision, cache in versions:
        frames: list[pd.DataFrame] = []
        dropped: dict[str, list[str]] = {}
        for a in AIRPORTS:
            city = City(a.city, a.lat, a.lon, a.tz)
            hourly = fetch_hourly(
                city,
                start - timedelta(days=1),
                end + timedelta(days=1),
                get=get,
                # its own directory: the cache is named by city, and London has moved
                cache_dir=raw_dir / "openmeteo_airports" / cache,
                pause_s=pause_s,
                variable=variable,
            )
            res = build_forecasts(city, hourly, start, end, lead=lead)
            frames.append(res.forecasts)
            dropped[a.city] = [d.isoformat() for d in res.dropped_dates]
        fc = pd.concat(frames, ignore_index=True)
        _write(fc, sample_dir / name)
        extra = {
            "window": {"start": start.isoformat(), "end": end.isoformat()},
            "model": MODEL,
            "variable": variable,
            "available_at_decision_time": at_decision,
            "dropped_dates": dropped,
        }
        entries.append(_entry(sample_dir, name, API_URL, OPENMETEO_LICENCE, len(fc), extra))
    return entries


def build_gfs_times(
    sample_dir: Path,
    raw_dir: Path,
    *,
    get: Getter = generic_get,
    max_seconds: float = 480.0,
    start: date = START,
    end: date = END,
) -> dict[str, Any] | None:
    """Write the publication times; ``None`` while some cycles are still to be asked for."""
    wanted = cycles(start - timedelta(days=1), end)  # the first target uses the day before
    times = fetch_times(wanted, raw_dir / "gfs_times.csv", get=get, max_seconds=max_seconds)
    if len(times) < len(wanted):
        print(f"publication times: {len(times)} of {len(wanted)} cycles so far; run again")
        return None
    df = times_frame(times)
    _write(df, sample_dir / GFS_TIMES_FILE)
    extra = {
        "forecast_hour": FORECAST_HOUR,
        "cycles": {"first": wanted[0].isoformat(), "last": wanted[-1].isoformat()},
        "absent_cycles": [c.isoformat() for c, m in sorted(times.items()) if m is None],
    }
    return _entry(sample_dir, GFS_TIMES_FILE, BUCKET_URL, GFS_TIMES_LICENCE, len(df), extra)


def main() -> None:
    """CLI entry point: ``python -m weather_pm_quant.ingest.airports``."""
    root = Path(__file__).resolve().parents[3]
    sample_dir, raw_dir = root / "data" / "sample", root / "data" / "raw"
    sample_dir.mkdir(parents=True, exist_ok=True)
    entries = build_airport_forecasts(sample_dir, raw_dir)
    update_manifest(sample_dir, entries)
    times = build_gfs_times(sample_dir, raw_dir)
    if times is not None:
        update_manifest(sample_dir, [times])
        entries.append(times)
    for e in entries:
        print(f"{e['path']}: {e['rows']} rows sha256={e['sha256'][:12]}")


if __name__ == "__main__":
    main()
