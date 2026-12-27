"""Tests for the Polymarket parsers on small hand-made inputs (no network)."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

import pytest
from polymarket_sample import CITIES, event_and_books

from weather_pm_quant.ingest.polymarket import (
    event_slug,
    fetch_books,
    fetch_event,
    parse_book,
    parse_bucket_label,
    parse_event,
    snapshot_rows,
    yes_token_id,
)


class TestBucketLabels:
    def test_fahrenheit_range_is_two_degrees_converted_to_c(self) -> None:
        b, unit = parse_bucket_label("60-61°F")
        assert unit == "F"
        assert b.lower == pytest.approx((60 - 32) * 5 / 9)
        assert b.upper == pytest.approx((62 - 32) * 5 / 9)

    def test_celsius_single_degree(self) -> None:
        b, unit = parse_bucket_label("16°C")
        assert (b.lower, b.upper, unit) == (16.0, 17.0, "C")

    def test_tails(self) -> None:
        below, _ = parse_bucket_label("11°C or below")
        above, _ = parse_bucket_label("21°C or higher")
        assert (below.lower, below.upper) == (None, 12.0)
        assert (above.lower, above.upper) == (21.0, None)
        f_below, _ = parse_bucket_label("59°F or below")
        assert f_below.upper == pytest.approx((60 - 32) * 5 / 9)

    @pytest.mark.parametrize("label", ["warm", "60-59°F", "", "16K"])
    def test_rejects_bad_labels(self, label: str) -> None:
        with pytest.raises(ValueError, match="bucket label"):
            parse_bucket_label(label)


class TestParseBook:
    def test_best_prices_independent_of_order(self) -> None:
        book = {
            "timestamp": "1768392000000",
            "bids": [{"price": "0.10", "size": "5"}, {"price": "0.30", "size": "7"}],
            "asks": [{"price": "0.90", "size": "1"}, {"price": "0.40", "size": "3"}],
        }
        top = parse_book(book)
        assert (top.bid, top.bid_size, top.ask, top.ask_size) == (0.30, 7.0, 0.40, 3.0)
        assert top.timestamp == datetime(2026, 1, 14, 12, tzinfo=UTC)
        assert parse_book({**book, "bids": book["bids"][::-1]}) == top

    def test_empty_sides(self) -> None:
        top = parse_book({"timestamp": "0", "bids": [], "asks": []})
        assert (top.bid, top.bid_size, top.ask, top.ask_size) == (0.0, 0.0, 1.0, 0.0)

    def test_rejects_crossed_and_out_of_range(self) -> None:
        with pytest.raises(ValueError, match="crossed"):
            parse_book(
                {
                    "timestamp": "0",
                    "bids": [{"price": "0.6", "size": "1"}],
                    "asks": [{"price": "0.5", "size": "1"}],
                }
            )
        with pytest.raises(ValueError, match="out of range"):
            parse_book({"timestamp": "0", "bids": [{"price": "1.5", "size": "1"}], "asks": []})


class TestParseEvent:
    @pytest.mark.parametrize("city", list(CITIES))
    def test_events_parse_into_valid_snapshots(self, city: str) -> None:
        event, books = event_and_books(city)
        snap = parse_event(event, books, city=city)
        assert len(snap.quotes) == 4
        assert snap.target_local_date == date(2026, 1, 15)
        assert snap.known_at.tzinfo is not None
        assert snap.quotes[0].bucket.lower is None
        assert snap.quotes[-1].bucket.upper is None
        assert snap.overround == pytest.approx(0.02 + 0.22 + 0.425 + 0.315 - 1.0)
        # The first bucket has no bid: the parser maps that to bid 0, size 0.
        assert (snap.quotes[0].bid, snap.quotes[0].bid_size) == (0.0, 0.0)

    def test_bucket_order_follows_threshold_not_list_order(self) -> None:
        event, books = event_and_books("london")
        event["markets"] = event["markets"][::-1]
        snap = parse_event(event, books, city="London")
        lows = [q.bucket.lower for q in snap.quotes]
        assert lows[0] is None
        assert lows[1:] == sorted(x for x in lows[1:] if x is not None)

    def test_known_at_is_latest_book_timestamp(self) -> None:
        event, books = event_and_books("london")
        latest = max(int(b["timestamp"]) for b in books)
        snap = parse_event(event, books, city="London")
        assert snap.known_at == datetime.fromtimestamp(latest / 1000, UTC)

    def test_missing_book_and_yes_token_are_errors(self) -> None:
        event, books = event_and_books("nyc")
        with pytest.raises(ValueError, match="no book"):
            parse_event(event, books[1:], city="NYC")
        bad = json.loads(json.dumps(event))
        bad["markets"][0]["outcomes"] = json.dumps(["Up", "Down"])
        with pytest.raises(ValueError, match="no YES token"):
            parse_event(bad, books, city="NYC")
        with pytest.raises(ValueError, match="no markets"):
            parse_event({**event, "markets": []}, books, city="NYC")

    def test_non_tiling_grid_is_rejected(self) -> None:
        event, books = event_and_books("london")
        bad = json.loads(json.dumps(event))
        del bad["markets"][2]
        with pytest.raises(ValueError, match="tile"):
            parse_event(bad, books, city="London")
        no_tail = json.loads(json.dumps(event))
        no_tail["markets"] = no_tail["markets"][1:]
        with pytest.raises(ValueError, match="open tail"):
            parse_event(no_tail, books, city="London")

    def test_yes_token_and_json_string_fields(self) -> None:
        event, _ = event_and_books("nyc")
        m = event["markets"][0]
        assert isinstance(m["outcomes"], str)  # live shape: JSON-encoded string
        assert yes_token_id(m) == json.loads(m["clobTokenIds"])[0]
        assert yes_token_id({**m, "outcomes": ["No", "Yes"], "clobTokenIds": ["a", "b"]}) == "b"
        with pytest.raises(ValueError, match="JSON list"):
            yes_token_id({**m, "outcomes": "42"})

    def test_snapshot_rows_have_known_at_on_every_row(self) -> None:
        event, books = event_and_books("chicago")
        df = snapshot_rows(parse_event(event, books, city="Chicago"))
        assert len(df) == 4
        assert df["known_at_utc"].notna().all()
        assert df["bucket_index"].tolist() == list(range(4))


class TestLiveShape:
    """Fetchers with injected transports; no network."""

    def test_event_slug(self) -> None:
        assert (
            event_slug("nyc", date(2026, 10, 26)) == "highest-temperature-in-nyc-on-october-26-2026"
        )

    def test_fetch_event_and_books(self) -> None:
        event, books = event_and_books("london")
        seen: dict[str, Any] = {}

        class Resp:
            def __init__(self, payload: Any) -> None:
                self.payload = payload

            def json(self) -> Any:
                return self.payload

            def raise_for_status(self) -> None:
                return None

        def get(url: str, params: Any) -> Resp:
            seen["get"] = (url, params)
            return Resp([event] if params["slug"] == "x" else [])

        def post(url: str, json: Any, timeout: int) -> Resp:
            seen["post"] = (url, json)
            return Resp(books)

        assert fetch_event("x", get=get) == event  # type: ignore[arg-type]
        assert fetch_event("y", get=get) is None  # type: ignore[arg-type]
        got = fetch_books(event, post=post)  # type: ignore[arg-type]
        assert got == books
        assert [b["token_id"] for b in seen["post"][1]] == [
            json.loads(m["clobTokenIds"])[0] for m in event["markets"]
        ]
