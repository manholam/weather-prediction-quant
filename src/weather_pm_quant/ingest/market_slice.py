"""Loader of the committed Polymarket slice: daily-maximum events with their order books.

Three files under ``data/sample/polymarket/`` (from the author's own archive of the public
order-book feed; see ``MANIFEST.json``):

* ``events.parquet``: one row per event and bucket: the lowest and highest whole degree that
  settles the bucket (null for an open tail), the unit, the settled flag, the taker fee rate
  recorded at the time and whether the event has a complete book at the decision;
* ``decision_books.parquet``: up to 10 price levels a side of every bucket's YES book at the
  decision, for complete events only;
* ``hourly_top.parquet``: best bid and ask of the latest book in each hour before the decision
  (``hours_before`` 0 to 24).

``quote_age_min`` is the decision time minus the time the book was known (the later of when it was
received and the venue's own time) in whole minutes, rounded down, so it is never negative. An
empty side has a null price and size. Loading validates every invariant and raises ``ValueError``
on the first breach.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd

SLICE_DIR = "polymarket"
N_BUCKETS = 11
MAX_LEVELS = 10
MAX_HOURS = 24
EXCLUSION_REASON = "no complete book in the hour before the decision"

# The hour (UTC, on the target date) at which the day-ahead public forecast is assumed known.
DECISION_HOUR_UTC = {"London": 0, "New York": 6, "Chicago": 6}

EVENT_KEYS = ["city", "target_date"]
BUCKET_KEYS = [*EVENT_KEYS, "bucket_index"]
_QUOTE_COLUMNS = ["bid_price", "bid_size", "ask_price", "ask_size", "quote_age_min"]
COLUMNS = {
    "events": [
        *BUCKET_KEYS,
        "lowest_degree",
        "highest_degree",
        "unit",
        "settled",
        "taker_fee_rate",
        "complete_book",
    ],
    "books": [*BUCKET_KEYS, "level", *_QUOTE_COLUMNS],
    "hourly": [*BUCKET_KEYS, "hours_before", *_QUOTE_COLUMNS],
}


@dataclass(frozen=True)
class MarketSlice:
    """The three tables of the slice."""

    events: pd.DataFrame
    books: pd.DataFrame
    hourly: pd.DataFrame


def decision_time(city: str, target_date: date) -> datetime:
    """The instant the decision for ``city`` on ``target_date`` is taken."""
    day = target_date
    return datetime(day.year, day.month, day.day, DECISION_HOUR_UTC[city], tzinfo=UTC)


def _require(ok: object, message: str) -> None:
    if not ok:
        raise ValueError(f"market slice: {message}")


def _check_events(events: pd.DataFrame) -> None:
    _require(set(events["city"]) <= set(DECISION_HOUR_UTC), "unknown city")
    _require(events["settled"].dtype == bool, "settled must be a boolean")
    _require(events["complete_book"].dtype == bool, "complete_book must be a boolean")
    _require(events["taker_fee_rate"].between(0.0, 1.0).all(), "taker fee rate outside [0, 1]")
    for key, event in events.sort_values(BUCKET_KEYS).groupby(EVENT_KEYS):
        _require(event["bucket_index"].tolist() == list(range(N_BUCKETS)), f"{key}: bucket count")
        low = event["lowest_degree"].tolist()
        high = event["highest_degree"].tolist()
        tiles = (
            pd.isna(low[0])
            and pd.isna(high[-1])
            and not any(pd.isna(v) for v in [*low[1:], *high[:-1]])
            and all(low[i + 1] == high[i] + 1 for i in range(N_BUCKETS - 1))
            and all(low[i] <= high[i] for i in range(1, N_BUCKETS - 1))
        )
        _require(tiles, f"{key}: buckets do not tile the whole degrees")
        _require(int(event["settled"].sum()) == 1, f"{key}: exactly one bucket must be settled")
        _require(
            event["unit"].nunique() == 1 and event["unit"].iloc[0] in ("C", "F"), f"{key}: unit"
        )
        _require(event["taker_fee_rate"].nunique() == 1, f"{key}: fee rate differs by bucket")
        _require(event["complete_book"].nunique() == 1, f"{key}: complete flag differs by bucket")


def _check_quotes(frame: pd.DataFrame, name: str) -> None:
    for side in ("bid", "ask"):
        price, size = frame[f"{side}_price"], frame[f"{side}_size"]
        _require((price.isna() == size.isna()).all(), f"{name}: price and size must come together")
        _require(price.dropna().between(0.0, 1.0).all(), f"{name}: price outside [0, 1]")
        _require((size.dropna() > 0.0).all(), f"{name}: size must be positive")
    _require(not (frame["bid_price"] >= frame["ask_price"]).any(), f"{name}: crossed book")
    _require((frame["quote_age_min"] >= 0).all(), f"{name}: a quote is after its decision")


def _check_books(books: pd.DataFrame, events: pd.DataFrame) -> None:
    _require(not books.duplicated([*BUCKET_KEYS, "level"]).any(), "books: duplicate row")
    _check_quotes(books, "books")
    _require((books["quote_age_min"] < 60).all(), "books: quote older than one hour")
    listed = events.loc[events["complete_book"], BUCKET_KEYS]
    held = books[BUCKET_KEYS].drop_duplicates()
    both = listed.merge(held, on=BUCKET_KEYS, how="outer", indicator=True)
    _require((both["_merge"] == "both").all(), "books must cover exactly the complete events")
    ordered = books.sort_values([*BUCKET_KEYS, "level"])
    by_bucket = ordered.groupby(BUCKET_KEYS)
    _require(
        (ordered["level"] == by_bucket.cumcount()).all()
        and ordered["level"].between(0, MAX_LEVELS - 1).all(),
        "books: levels must count from 0",
    )
    for side, sign in (("bid", -1.0), ("ask", 1.0)):
        price = ordered[f"{side}_price"]
        previous = by_bucket[f"{side}_price"].shift()
        deeper = ordered["level"] > 0
        # A level exists only below another one, and each is worse than the one above it.
        ok = price.isna() | ~deeper | (sign * (price - previous) > 0.0)
        _require(ok.all(), f"books: {side} price levels out of order")


def _check_hourly(hourly: pd.DataFrame, events: pd.DataFrame) -> None:
    _require(not hourly.duplicated([*BUCKET_KEYS, "hours_before"]).any(), "hourly: duplicate row")
    _check_quotes(hourly, "hourly")
    _require(hourly["hours_before"].between(0, MAX_HOURS).all(), "hourly: hour outside 0 to 24")
    _require(
        (hourly["quote_age_min"] // 60 == hourly["hours_before"]).all(),
        "hourly: quote age does not match its hour",
    )
    known = hourly[BUCKET_KEYS].merge(
        events[BUCKET_KEYS], on=BUCKET_KEYS, how="left", indicator=True
    )
    _require((known["_merge"] == "both").all(), "hourly: row without an event")


def validate_market_slice(data: MarketSlice) -> None:
    """Raise ``ValueError`` unless all three tables satisfy the slice's invariants."""
    for name, columns in COLUMNS.items():
        frame: pd.DataFrame = getattr(data, name)
        _require(list(frame.columns) == columns, f"{name}: columns {list(frame.columns)}")
    _require(not data.events.duplicated(BUCKET_KEYS).any(), "events: duplicate row")
    _check_events(data.events)
    _check_books(data.books, data.events)
    _check_hourly(data.hourly, data.events)


def load_market_slice(directory: Path) -> MarketSlice:
    """Read and validate the three files in ``directory``."""
    data = MarketSlice(
        events=pd.read_parquet(directory / "events.parquet"),
        books=pd.read_parquet(directory / "decision_books.parquet"),
        hourly=pd.read_parquet(directory / "hourly_top.parquet"),
    )
    validate_market_slice(data)
    return data
