"""The committed data sample and its MANIFEST, and the offline Polymarket snapshot fetch."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from polymarket_sample import event_and_books

from weather_pm_quant.ingest import fetch, sample
from weather_pm_quant.ingest.openmeteo import PUBLICATION_LAG
from weather_pm_quant.store import KNOWN_AT, Store
from weather_pm_quant.studies.public_forecast import load_airport_store

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"


def _manifest() -> list[dict[str, Any]]:
    files: list[dict[str, Any]] = json.loads((SAMPLE / "MANIFEST.json").read_text())["files"]
    return files


class TestCommittedSample:
    def test_manifest_lists_every_file_with_its_hash_and_rows(self) -> None:
        listed = {f["path"]: f for f in _manifest()}
        on_disk = {p.relative_to(SAMPLE).as_posix() for p in SAMPLE.rglob("*") if p.is_file()}
        assert on_disk - {"MANIFEST.json"} == set(listed)
        for name, entry in listed.items():
            assert entry["url"] and entry["licence"] and entry["fetched_at"]
            assert sample.sha256_file(SAMPLE / name) == entry["sha256"]
            assert len(pd.read_parquet(SAMPLE / name)) == entry["rows"]

    def test_day_ahead_forecast_follows_the_known_at_rule(self) -> None:
        fc = pd.read_parquet(SAMPLE / "openmeteo_airport_dayahead_tmax.parquet")
        assert set(fc["model"]) == {"gfs_global"}
        assert (fc["known_at_utc"] - fc["cycle_time_utc"] == PUBLICATION_LAG).all()
        # 00:00 UTC on the target day for London, 06:00 UTC for New York and Chicago.
        day = pd.to_datetime(fc["target_local_date"], utc=True)
        hours = fc["city"].map({"London": 0, "New York": 6, "Chicago": 6})
        assert (fc["known_at_utc"] == day + pd.to_timedelta(hours, unit="h")).all()

    def test_sample_loads_into_store_and_as_of_is_causal(self, tmp_path: Path) -> None:
        store = Store(tmp_path)
        load_airport_store(store, SAMPLE)
        as_of = datetime(2025, 1, 1, tzinfo=UTC)
        for table in ("observations", "forecasts"):
            everything = store.as_of(table, datetime(2100, 1, 1, tzinfo=UTC))
            out = store.as_of(table, as_of)
            assert 0 < len(out) < len(everything)
            assert (out[KNOWN_AT] <= pd.Timestamp(as_of)).all()


class Resp:
    def __init__(self, payload: Any) -> None:
        self.payload = payload

    def json(self) -> Any:
        return self.payload

    def raise_for_status(self) -> None:
        return None


class TestFetch:
    def test_fetch_snapshots_offline(self, tmp_path: Path) -> None:
        both = {key: event_and_books(key) for key in ("nyc", "london")}

        def fake_get(url: str, params: Any) -> Resp:
            slug: str = params["slug"]
            for key, (event, _) in both.items():
                if f"-in-{key}-on-january-14-2026" in slug:
                    return Resp([event])
            return Resp([])

        def fake_post(url: str, json: Any, timeout: int) -> Resp:
            key = json[0]["token_id"].split("-")[0]
            return Resp(both[key][1])

        stored = fetch.fetch_snapshots(
            tmp_path,
            today=date(2026, 1, 14),
            get=fake_get,
            post=fake_post,
            pause_s=0,  # type: ignore[arg-type]
        )
        assert stored == [
            "highest-temperature-in-nyc-on-january-14-2026",
            "highest-temperature-in-london-on-january-14-2026",
        ]
        snaps = Store(tmp_path / "store").as_of(
            "market_snapshots", datetime(2030, 1, 1, tzinfo=UTC)
        )
        assert snaps["city"].nunique() == 2
        assert list(tmp_path.glob("polymarket/*/*.event.json"))

    def test_fetch_main_is_wired(self, monkeypatch: pytest.MonkeyPatch) -> None:
        called: list[str] = []
        monkeypatch.setattr(fetch, "fetch_snapshots", lambda *a, **k: called.append("fetch") or [])
        fetch.main()
        assert called == ["fetch"]
