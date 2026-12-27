"""Frozen dataclasses at the module boundaries.

Conventions shared by every schema:

* ``known_at`` is the instant a row becomes visible to a decision maker. It is always a
  timezone-aware UTC ``datetime``; as-of reads must never use a row before it.
* ``*_local_date`` is a calendar date in the *station's* local time zone (the settlement day).
* Temperatures are degrees Celsius.
* Prices are probabilities of a binary YES contract, in ``[0, 1]``.

Validation lives in ``__post_init__`` so a malformed row fails at construction, not downstream.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime


def _require_utc(name: str, value: datetime) -> None:
    """Reject naive or non-UTC datetimes."""
    offset = value.utcoffset()
    if offset is None or offset.total_seconds() != 0:
        raise ValueError(f"{name} must be a timezone-aware UTC datetime, got {value!r}")


@dataclass(frozen=True)
class Bucket:
    """Half-open temperature interval ``[lower, upper)``; ``None`` marks an open tail."""

    lower: float | None
    upper: float | None

    def __post_init__(self) -> None:
        if self.lower is not None and self.upper is not None and not self.lower < self.upper:
            raise ValueError(f"empty bucket: lower={self.lower} upper={self.upper}")


@dataclass(frozen=True)
class BucketQuote:
    """Level-1 order book of one bucket's YES contract. Sizes are in contracts."""

    bucket: Bucket
    bid: float
    ask: float
    bid_size: float
    ask_size: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.bid <= self.ask <= 1.0:
            raise ValueError(f"need 0 <= bid <= ask <= 1, got bid={self.bid} ask={self.ask}")
        if self.bid_size < 0.0 or self.ask_size < 0.0:
            raise ValueError("sizes must be non-negative")

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)


@dataclass(frozen=True)
class MarketSnapshot:
    """A partition of the temperature line into buckets with one L1 quote each, at ``known_at``.

    ``quotes`` are ordered by bucket position and must tile the line without overlap (that
    is the venue's job; only non-emptiness is checked here).
    """

    market_id: str
    city: str
    target_local_date: date
    known_at: datetime
    quotes: tuple[BucketQuote, ...]

    def __post_init__(self) -> None:
        _require_utc("known_at", self.known_at)
        if not self.quotes:
            raise ValueError("a snapshot needs at least one quote")

    @property
    def overround(self) -> float:
        """Sum of bucket mids minus one (zero for a fair book)."""
        return sum(q.mid for q in self.quotes) - 1.0


@dataclass(frozen=True)
class BookLevel:
    """One ask level of a binary-contract book: price in (0, 1) and size > 0 contracts."""

    price: float
    size: float

    def __post_init__(self) -> None:
        if not 0.0 < self.price < 1.0:
            raise ValueError(f"price must be in (0, 1), got {self.price}")
        if self.size <= 0.0:
            raise ValueError(f"size must be positive, got {self.size}")


__all__ = [
    "BookLevel",
    "Bucket",
    "BucketQuote",
    "MarketSnapshot",
]
