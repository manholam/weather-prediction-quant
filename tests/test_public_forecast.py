"""The pinned airport forecast of the market study. Hand-made data except one coverage check."""

from __future__ import annotations

import shutil
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from airport_sample import DAY_AHEAD, SAME_DAY, TRUTH, write_airport_sample

from weather_pm_quant.ingest.market_slice import decision_time
from weather_pm_quant.store import Store
from weather_pm_quant.studies import public_forecast as pf

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"
FIRST, LAST = date(2028, 11, 1), date(2030, 1, 4)
DAYS = [date(2030, 1, 1) + timedelta(days=i) for i in range(4)]
CITIES = ["Chicago", "London", "New York"]
EVENTS = pd.DataFrame([(c, d) for c in CITIES for d in DAYS], columns=["city", "target_date"])
SECOND = timedelta(seconds=1)


@pytest.fixture(scope="module")
def sample_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("airport")
    write_airport_sample(path, FIRST, LAST)
    return path


@pytest.fixture(scope="module")
def base(sample_dir: Path) -> pd.DataFrame:
    return pf.public_forecast(sample_dir, EVENTS)


def _store(sample_dir: Path, root: Path) -> Store:
    store = Store(root)
    pf.load_airport_store(store, sample_dir)
    return store


def _revision(store: Store, table: str, city: str, day: date, known_at: datetime) -> None:
    """Append a wildly wrong new version of one row, published at ``known_at``."""
    column = "local_date" if table == "observations" else "target_local_date"
    rows = store.as_of(table, pf.AFTER_THE_FACT)
    row = rows[(rows["city"] == city) & (rows[column] == day)]
    assert len(row) == 1
    store.append(table, row.assign(tmax_c=1000.0, known_at_utc=pd.Timestamp(known_at)))


class TestFrame:
    def test_covers_every_event_with_both_models(self, base: pd.DataFrame) -> None:
        assert list(base.columns) == list(pf.FORECAST_COLUMNS)
        assert len(base) == 2 * len(EVENTS)
        assert set(base["model"]) == {"emos", "climatology"}
        assert not base.duplicated(["city", "target_date", "model"]).any()
        assert np.isfinite(base[["mean_c", "sd_c"]].to_numpy()).all()
        assert (base["sd_c"] > 0).all()

    def test_known_at_never_exceeds_the_decision_time(self, base: pd.DataFrame) -> None:
        for row in base.itertuples():
            assert row.known_at_utc <= decision_time(row.city, row.target_date)

    def test_repeated_events_give_one_row_each(self, sample_dir: Path) -> None:
        twice = pd.concat([EVENTS.iloc[:2], EVENTS.iloc[:2]])
        assert len(pf.public_forecast(sample_dir, twice)) == 4

    @pytest.mark.parametrize("name", [TRUTH, DAY_AHEAD])
    def test_a_missing_training_day_raises(
        self, sample_dir: Path, tmp_path: Path, name: str
    ) -> None:
        shutil.copytree(sample_dir, tmp_path, dirs_exist_ok=True)
        column = "local_date" if name == TRUTH else "target_local_date"
        rows = pd.read_parquet(tmp_path / name)
        hole = (rows["city"] == "London") & (rows[column] == DAYS[0] - timedelta(days=200))
        assert hole.sum() == 1
        rows[~hole].to_parquet(tmp_path / name, index=False)
        with pytest.raises(ValueError, match="London 2030-01-01"):
            pf.public_forecast(tmp_path, EVENTS)

    def test_an_event_without_a_forecast_raises(self, sample_dir: Path) -> None:
        beyond = pd.DataFrame({"city": ["London"], "target_date": [LAST + timedelta(days=1)]})
        with pytest.raises(ValueError, match="no day-ahead forecast"):
            pf.public_forecast(sample_dir, beyond)

    def test_hash_is_of_the_content_not_the_row_order(self, base: pd.DataFrame) -> None:
        digest = pf.frame_sha256(base)
        assert len(digest) == 64
        assert pf.frame_sha256(base.iloc[::-1]) == digest
        moved = base.assign(mean_c=base["mean_c"] + 1e-6)
        assert pf.frame_sha256(moved) != digest


class TestAsOf:
    def test_injected_future_forecast_is_invisible(
        self, sample_dir: Path, base: pd.DataFrame, tmp_path: Path
    ) -> None:
        last = DAYS[-1]
        store = _store(sample_dir, tmp_path / "late")
        for city in CITIES:
            _revision(store, "forecasts", city, last, decision_time(city, last) + SECOND)
        pd.testing.assert_frame_equal(pf.frame_from_store(store, EVENTS), base)

        store = _store(sample_dir, tmp_path / "early")
        _revision(store, "forecasts", "London", last, decision_time("London", last))
        changed = pf.frame_from_store(store, EVENTS)["mean_c"] != base["mean_c"]
        assert changed.sum() == 1  # the EMOS mean of that one event

    def test_injected_future_observation_is_invisible(
        self, sample_dir: Path, base: pd.DataFrame, tmp_path: Path
    ) -> None:
        day, cut = DAYS[0] - timedelta(days=30), DAYS[1]
        store = _store(sample_dir, tmp_path / "late")
        _revision(store, "observations", "New York", day, decision_time("New York", cut) + SECOND)
        after = pf.frame_from_store(store, EVENTS)
        upto = base["target_date"] <= cut
        pd.testing.assert_frame_equal(after[upto], base[upto])
        later = ~upto & (base["city"] == "New York") & (base["model"] == "emos")
        assert (after.loc[later, "sd_c"] != base.loc[later, "sd_c"]).all()


class TestSameDayForecastCannotBeUsed:
    def test_the_day_ahead_file_name_is_fixed(self) -> None:
        assert pf.FORECAST_FILE == DAY_AHEAD
        assert pf.INPUT_FILES == (TRUTH, DAY_AHEAD)

    def test_the_same_day_file_is_never_read(
        self, sample_dir: Path, base: pd.DataFrame, tmp_path: Path
    ) -> None:
        shutil.copytree(sample_dir, tmp_path, dirs_exist_ok=True)
        (tmp_path / SAME_DAY).write_bytes(b"not parquet")
        pd.testing.assert_frame_equal(pf.public_forecast(tmp_path, EVENTS), base)

    def test_same_day_rows_under_the_day_ahead_name_are_refused(
        self, sample_dir: Path, tmp_path: Path
    ) -> None:
        shutil.copytree(sample_dir, tmp_path, dirs_exist_ok=True)
        shutil.copyfile(tmp_path / SAME_DAY, tmp_path / DAY_AHEAD)
        with pytest.raises(ValueError, match="not day-ahead"):
            pf.public_forecast(tmp_path, EVENTS)

    def test_no_fall_back_when_the_day_ahead_file_is_absent(
        self, sample_dir: Path, tmp_path: Path
    ) -> None:
        shutil.copytree(sample_dir, tmp_path, dirs_exist_ok=True)
        (tmp_path / DAY_AHEAD).unlink()
        with pytest.raises(FileNotFoundError):
            pf.public_forecast(tmp_path, EVENTS)


def test_committed_sample_covers_every_event() -> None:
    """Reads the events' keys only: no price, no settled bucket, no observed target."""
    events = pd.read_parquet(
        SAMPLE / "polymarket" / "events.parquet", columns=["city", "target_date"]
    ).drop_duplicates()
    frame = pf.public_forecast(SAMPLE, events)
    assert len(frame) == 2 * len(events) == 318
    assert frame["mean_c"].between(-30.0, 45.0).all()
    assert frame["sd_c"].between(0.1, 15.0).all()
    for row in frame.itertuples():
        assert row.known_at_utc <= decision_time(row.city, row.target_date)
