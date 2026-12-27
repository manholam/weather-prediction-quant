"""Loader invariants of the committed market slice. No forecast appears here."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from weather_pm_quant.ingest.market_slice import (
    SLICE_DIR,
    MarketSlice,
    decision_time,
    load_market_slice,
    validate_market_slice,
)
from weather_pm_quant.ingest.sample import sha256_file

SAMPLE = Path(__file__).resolve().parent.parent / "data" / "sample"


@pytest.fixture(scope="module")
def committed() -> MarketSlice:
    return load_market_slice(SAMPLE / SLICE_DIR)


def test_decision_time_is_a_fixed_utc_hour() -> None:
    day = date(2026, 9, 1)
    assert decision_time("London", day) == datetime(2026, 9, 1, 0, tzinfo=UTC)
    assert decision_time("New York", day) == datetime(2026, 9, 1, 6, tzinfo=UTC)
    assert decision_time("Chicago", day) == datetime(2026, 9, 1, 6, tzinfo=UTC)
    with pytest.raises(KeyError):
        decision_time("Paris", day)


class TestCommittedSlice:
    def test_covers_every_day_of_the_window(self, committed: MarketSlice) -> None:
        events = committed.events.groupby(["city", "target_date"]).size()
        assert len(events) == 3 * 53
        assert (events == 11).all()
        assert committed.events["target_date"].min() == date(2026, 8, 24)
        assert committed.events["target_date"].max() == date(2026, 10, 15)

    def test_no_quote_is_after_its_decision(self, committed: MarketSlice) -> None:
        assert committed.books["quote_age_min"].between(0, 59).all()
        hourly = committed.hourly
        assert hourly["hours_before"].between(0, 24).all()
        assert (hourly["quote_age_min"] // 60 == hourly["hours_before"]).all()

    def test_quote_ages_are_whole_minutes_only(self, committed: MarketSlice) -> None:
        for frame in (committed.books, committed.hourly):
            assert [c for c in frame.columns if "age" in c] == ["quote_age_min"]
            assert frame["quote_age_min"].dtype.kind == "i"

    def test_one_settled_bucket_and_no_crossed_book(self, committed: MarketSlice) -> None:
        assert (committed.events.groupby(["city", "target_date"])["settled"].sum() == 1).all()
        for frame in (committed.books, committed.hourly):
            assert not (frame["bid_price"] >= frame["ask_price"]).any()
            for column in ("bid_price", "ask_price"):
                assert frame[column].dropna().between(0.0, 1.0).all()

    def test_books_exist_exactly_for_complete_events(self, committed: MarketSlice) -> None:
        events = committed.events
        complete = events[events["complete_book"]].set_index(["city", "target_date"])
        books = committed.books.set_index(["city", "target_date"])
        assert set(books.index) == set(complete.index)
        excluded = events[~events["complete_book"]][["city", "target_date"]].drop_duplicates()
        assert len(excluded) == 2

    def test_manifest_records_the_files_and_the_exclusions(self) -> None:
        manifest = json.loads((SAMPLE / "MANIFEST.json").read_text())
        entries = {f["path"]: f for f in manifest["files"] if f["path"].startswith(f"{SLICE_DIR}/")}
        assert set(entries) == {
            f"{SLICE_DIR}/{name}.parquet" for name in ("events", "decision_books", "hourly_top")
        }
        for path, entry in entries.items():
            assert sha256_file(SAMPLE / path) == entry["sha256"]
            assert len(pd.read_parquet(SAMPLE / path)) == entry["rows"]
            assert "cannot be fetched again" in entry["licence"]
            assert entry["extraction"]
            assert entry["url"] == "https://polymarket.com/tos"
        excluded = entries[f"{SLICE_DIR}/events.parquet"]["excluded"]
        assert {e["reason"] for e in excluded} == {
            "no complete book in the hour before the decision"
        }
        assert sum((SAMPLE / p).stat().st_size for p in entries) < 500_000


def _copy(data: MarketSlice) -> MarketSlice:
    return MarketSlice(data.events.copy(), data.books.copy(), data.hourly.copy())


class TestValidationRejects:
    @pytest.mark.parametrize(
        ("table", "column", "value", "message"),
        [
            ("events", "lowest_degree", 3, "tile"),
            ("events", "settled", True, "settled"),
            ("events", "complete_book", False, "complete"),
            ("books", "quote_age_min", -1, "after its decision"),
            ("books", "ask_price", 1.5, "price"),
            ("books", "bid_price", 1.0, "crossed"),
            ("books", "ask_size", 0.0, "size"),
            ("hourly", "quote_age_min", 1_501, "hour"),
        ],
    )
    def test_one_bad_value(
        self, committed: MarketSlice, table: str, column: str, value: object, message: str
    ) -> None:
        bad = _copy(committed)
        frame: pd.DataFrame = getattr(bad, table)
        quoted = frame.index[frame.filter(["bid_price", "ask_price"]).notna().all(axis=1)]
        row = frame.index[1] if table == "events" else quoted[0]
        if column == "settled":
            event = frame.iloc[:11]
            row = event.index[~event["settled"]][0]
        frame.loc[row, column] = value
        with pytest.raises(ValueError, match=message):
            validate_market_slice(bad)

    def test_missing_column(self, committed: MarketSlice) -> None:
        bad = MarketSlice(committed.events.drop(columns="unit"), committed.books, committed.hourly)
        with pytest.raises(ValueError, match="columns"):
            validate_market_slice(bad)

    def test_duplicate_row(self, committed: MarketSlice) -> None:
        books = pd.concat([committed.books, committed.books.iloc[[0]]], ignore_index=True)
        with pytest.raises(ValueError, match="duplicate"):
            validate_market_slice(MarketSlice(committed.events, books, committed.hourly))

    def test_missing_bucket_book(self, committed: MarketSlice) -> None:
        books = committed.books
        first = books.iloc[0]
        gone = (
            (books["city"] == first["city"])
            & (books["target_date"] == first["target_date"])
            & (books["bucket_index"] == 0)
        )
        with pytest.raises(ValueError, match="complete"):
            validate_market_slice(MarketSlice(committed.events, books[~gone], committed.hourly))
