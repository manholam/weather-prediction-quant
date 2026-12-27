"""Invariants of the airport daily maxima and their loader."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path

import pandas as pd
import pytest

from weather_pm_quant.ingest.sample import sha256_file
from weather_pm_quant.ingest.stations import AIRPORTS, TMAX_FILE, load_station_tmax

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"


def observation_known_at(local_date: date) -> datetime:
    """The assumption: a day's maximum is known at 12:00 UTC on the day after."""
    return datetime.combine(local_date + timedelta(days=1), time(12), UTC)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station": ["KLGA", "EGLC"],
            "city": ["New York", "London"],
            "local_date": [date(2024, 6, 1), date(2024, 6, 1)],
            "tmax_c": [21.4, 18.0],
            "known_at_utc": pd.to_datetime([observation_known_at(date(2024, 6, 1))] * 2, utc=True),
        }
    )


class TestCommittedValues:
    def test_every_date_is_present_or_listed_as_missing(self) -> None:
        df = load_station_tmax(SAMPLE / TMAX_FILE)
        manifest = json.loads((SAMPLE / "MANIFEST.json").read_text())
        entry = next(f for f in manifest["files"] if f["path"] == TMAX_FILE)
        assert entry["rows"] == len(df)
        assert entry["sha256"] == sha256_file(SAMPLE / TMAX_FILE)
        start, end = (date.fromisoformat(entry["window"][k]) for k in ("start", "end"))
        days = {start + timedelta(days=i) for i in range((end - start).days + 1)}
        for airport in AIRPORTS:
            have = set(df.loc[df["station"] == airport.station, "local_date"])
            missing = {date.fromisoformat(d) for d in entry["missing_dates"][airport.station]}
            assert not have & missing
            assert have | missing == days

    def test_known_at_is_the_observation_assumption(self) -> None:
        df = load_station_tmax(SAMPLE / TMAX_FILE)
        expected = [observation_known_at(d) for d in df["local_date"]]
        assert (df["known_at_utc"] == pd.to_datetime(pd.Series(expected), utc=True)).all()


class TestLoader:
    def test_accepts_a_good_file(self, tmp_path: Path) -> None:
        _frame().to_parquet(tmp_path / "f.parquet", index=False)
        assert len(load_station_tmax(tmp_path / "f.parquet")) == 2

    @pytest.mark.parametrize(
        ("column", "value", "message"),
        [
            ("station", "KJFK", "unknown station"),
            ("city", "Chicago", "unknown station"),
            ("tmax_c", 99.0, "out of range"),
            ("tmax_c", None, "missing values"),
            ("known_at_utc", pd.Timestamp("2024-06-01T23:00Z"), "before the day has ended"),
        ],
    )
    def test_rejects_a_bad_value(
        self, tmp_path: Path, column: str, value: object, message: str
    ) -> None:
        df = _frame()
        df.loc[0, column] = value
        df.to_parquet(tmp_path / "f.parquet", index=False)
        with pytest.raises(ValueError, match=message):
            load_station_tmax(tmp_path / "f.parquet")

    def test_rejects_repeats_and_extra_columns(self, tmp_path: Path) -> None:
        pd.concat([_frame(), _frame()]).to_parquet(tmp_path / "f.parquet", index=False)
        with pytest.raises(ValueError, match="repeated"):
            load_station_tmax(tmp_path / "f.parquet")
        _frame().assign(extra=1).to_parquet(tmp_path / "f.parquet", index=False)
        with pytest.raises(ValueError, match="columns"):
            load_station_tmax(tmp_path / "f.parquet")
