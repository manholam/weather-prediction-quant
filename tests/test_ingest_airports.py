"""Tests for the airport forecasts, GFS file times, retries and the manifest (offline)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import requests

from weather_pm_quant.ingest import airports, gfs_times, http, sample
from weather_pm_quant.ingest.openmeteo import SAME_DAY_VARIABLE, VARIABLE
from weather_pm_quant.ingest.stations import TMAX_FILE, load_station_tmax
from weather_pm_quant.studies.airport_skill import LAST_SCORED_DATE

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"
DAY = date(2024, 6, 1)


class Resp:
    def __init__(self, text: str = "", payload: Any = None, status_code: int = 200) -> None:
        self.text = text
        self.payload = payload
        self.status_code = status_code

    def json(self) -> Any:
        return self.payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def _listing(*keys: tuple[str, str]) -> str:
    items = "".join(
        f"<Contents><Key>{k}</Key><LastModified>{m}</LastModified></Contents>" for k, m in keys
    )
    ns = "http://s3.amazonaws.com/doc/2006-03-01/"
    return f'<?xml version="1.0"?><ListBucketResult xmlns="{ns}">{items}</ListBucketResult>'


def fake_get(url: str, params: Any) -> Any:
    if url == gfs_times.BUCKET_URL:
        key = params["prefix"]
        if key.startswith("gfs.20240601/12/"):
            return Resp(_listing())
        return Resp(
            _listing((key, "2024-06-01T03:40:00.000Z"), (key + ".idx", "2030-01-01T00:00:00.000Z"))
        )
    if "start_date" in params:
        lo = datetime.fromisoformat(params["start_date"]).replace(tzinfo=UTC)
        hi = datetime.fromisoformat(params["end_date"]).replace(tzinfo=UTC) + timedelta(days=1)
        hours = int((hi - lo).total_seconds() // 3600)
        times = [f"{lo + timedelta(hours=i):%Y-%m-%dT%H:%M}" for i in range(hours)]
        value = 12.0 if params["hourly"] == SAME_DAY_VARIABLE else 11.0
        return Resp(payload={"hourly": {"time": times, params["hourly"]: [value] * hours}})
    raise AssertionError(f"unexpected request: {url}")


class TestGfsTimes:
    def test_key_and_cycles(self) -> None:
        got = gfs_times.cycles(DAY, DAY)
        assert [c.hour for c in got] == [0, 6, 12, 18]
        assert gfs_times.file_key(got[1]) == ("gfs.20240601/06/atmos/gfs.t06z.pgrb2.0p25.f030")

    def test_exact_key_only(self) -> None:
        got = gfs_times.last_modified(datetime(2024, 6, 1, tzinfo=UTC), get=fake_get)
        assert got == datetime(2024, 6, 1, 3, 40, tzinfo=UTC)

    def test_error_body_is_not_an_absent_file(self) -> None:
        with pytest.raises(ValueError, match="unexpected"):
            gfs_times.last_modified(
                datetime(2024, 6, 1, tzinfo=UTC),
                get=lambda u, p: Resp("<Error/>"),  # type: ignore[arg-type,return-value]
            )

    def test_resume_absent_and_time_limit(self, tmp_path: Path) -> None:
        cache = tmp_path / "t.csv"
        wanted = gfs_times.cycles(DAY, DAY)
        assert gfs_times.fetch_times(wanted, cache, get=fake_get, max_seconds=0) == {}
        got = gfs_times.fetch_times(wanted, cache, get=fake_get)
        assert len(got) == 4 and got[wanted[2]] is None
        again = gfs_times.fetch_times(wanted, cache, get=None)  # type: ignore[arg-type]
        assert again == got
        frame = gfs_times.times_frame(got)
        assert list(frame.columns) == ["cycle_time_utc", "last_modified_utc"]
        assert len(frame) == 3


class TestBuild:
    def test_files_and_manifest_merge(self, tmp_path: Path) -> None:
        out, raw = tmp_path / "sample", tmp_path / "raw"
        out.mkdir()
        other = {"path": "other.parquet", "rows": 1}
        (out / "MANIFEST.json").write_text(json.dumps({"window": {"a": 1}, "files": [other]}))
        kw: dict[str, Any] = {"get": fake_get, "start": DAY, "end": DAY}
        forecasts = airports.build_airport_forecasts(out, raw, pause_s=0, **kw)
        times = airports.build_gfs_times(out, raw, **kw)
        assert times is not None and times["absent_cycles"] == ["2024-06-01T12:00:00+00:00"]
        entries = [*forecasts, times]
        airports.update_manifest(out, entries)
        airports.update_manifest(out, entries)
        manifest = json.loads((out / "MANIFEST.json").read_text())
        assert manifest["window"] == {"a": 1}
        assert manifest["files"][0] == other
        assert [f["path"] for f in manifest["files"][1:]] == [e["path"] for e in entries]
        for e in entries:
            assert sample.sha256_file(out / e["path"]) == e["sha256"]
        assert [e["available_at_decision_time"] for e in forecasts] == [True, False]
        day_ahead = pd.read_parquet(out / airports.DAY_AHEAD_FILE)
        same_day = pd.read_parquet(out / airports.SAME_DAY_FILE)
        assert set(day_ahead["tmax_c"]) == {11.0} and set(same_day["tmax_c"]) == {12.0}
        assert (same_day["known_at_utc"] > day_ahead["known_at_utc"]).all()

    def test_unfinished_times_write_nothing(self, tmp_path: Path) -> None:
        got = airports.build_gfs_times(
            tmp_path, tmp_path, get=fake_get, max_seconds=0, start=DAY, end=DAY
        )
        assert got is None and not (tmp_path / airports.GFS_TIMES_FILE).exists()

    def test_main_is_wired(self, monkeypatch: pytest.MonkeyPatch) -> None:
        entry = {"path": "x", "rows": 1, "sha256": "0" * 64}
        written: list[int] = []
        monkeypatch.setattr(airports, "build_airport_forecasts", lambda *a: [entry])
        monkeypatch.setattr(airports, "build_gfs_times", lambda *a: entry)
        monkeypatch.setattr(airports, "update_manifest", lambda d, e: written.append(len(e)))
        airports.main()
        assert written == [1, 1]

    def test_sample_rebuild_keeps_foreign_entries(self, tmp_path: Path) -> None:
        out = tmp_path / "sample"
        out.mkdir()
        other = {"path": "other.parquet", "rows": 1}
        (out / "MANIFEST.json").write_text(json.dumps({"files": [other]}))

        def get(url: str, params: Any) -> Any:
            if url.endswith(".dly"):
                return Resp("")
            return Resp(payload={"hourly": {"time": [], VARIABLE: []}})

        manifest = sample.build_sample(out, tmp_path / "raw", get=get, pause_s=0)
        assert manifest["files"][-1] == other


class TestGenericGet:
    def test_retries_busy_then_succeeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        replies: list[Any] = [requests.ConnectionError(), Resp(status_code=503), Resp("ok")]
        agents: list[str] = []
        waits: list[float] = []

        def get(url: str, **kw: Any) -> Any:
            agents.append(kw["headers"]["User-Agent"])
            reply = replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply

        monkeypatch.setattr(requests, "get", get)
        assert http.generic_get("u", sleep=waits.append).text == "ok"
        assert waits == [5.0, 10.0]
        assert set(agents) == {http.GENERIC_USER_AGENT}

    @pytest.mark.parametrize(
        "reply", [Resp(status_code=503), requests.Timeout(), Resp("", None, 404)]
    )
    def test_gives_up(self, monkeypatch: pytest.MonkeyPatch, reply: Any) -> None:
        def get(url: str, **kw: Any) -> Any:
            if isinstance(reply, Exception):
                raise reply
            return reply

        monkeypatch.setattr(requests, "get", get)
        with pytest.raises(requests.RequestException):
            http.generic_get("u", sleep=lambda s: None)


class TestCommittedFiles:
    def test_manifest_lists_the_files(self) -> None:
        listed = {f["path"] for f in json.loads((SAMPLE / "MANIFEST.json").read_text())["files"]}
        assert {
            TMAX_FILE,
            airports.DAY_AHEAD_FILE,
            airports.SAME_DAY_FILE,
            airports.GFS_TIMES_FILE,
        } <= listed

    def test_truth_and_forecasts(self) -> None:
        obs = load_station_tmax(SAMPLE / TMAX_FILE)
        assert obs["local_date"].min() == airports.START
        assert obs["local_date"].max() == airports.END
        day_ahead = pd.read_parquet(SAMPLE / airports.DAY_AHEAD_FILE)
        same_day = pd.read_parquet(SAMPLE / airports.SAME_DAY_FILE)
        both = day_ahead.merge(same_day, on=["city", "target_local_date"])
        assert len(both) == len(day_ahead)
        assert (both["known_at_utc_y"] > both["known_at_utc_x"]).all()
        # Forecast error is measured only up to the last date before the market slice.
        obs = obs[obs["local_date"] <= LAST_SCORED_DATE]
        for fc in (day_ahead, same_day):
            j = obs.merge(
                fc, left_on=["city", "local_date"], right_on=["city", "target_local_date"]
            )
            err = (j["tmax_c_y"] - j["tmax_c_x"]).abs().groupby(j["city"]).mean()
            assert err.max() < 2.5

    def test_publication_times_follow_their_cycles(self) -> None:
        df = pd.read_parquet(SAMPLE / airports.GFS_TIMES_FILE)
        assert df["cycle_time_utc"].is_unique
        assert (df["last_modified_utc"] > df["cycle_time_utc"]).all()
