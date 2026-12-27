"""Tests for the boundary dataclasses in ``weather_pm_quant.schemas``."""

from __future__ import annotations

import dataclasses
from datetime import UTC, date, datetime, timedelta, timezone

import pytest

from weather_pm_quant.schemas import (
    BookLevel,
    Bucket,
    BucketQuote,
    MarketSnapshot,
)

T0 = datetime(2024, 1, 1, 12, tzinfo=UTC)


def _quote(
    lower: float | None, upper: float | None, bid: float = 0.2, ask: float = 0.3
) -> BucketQuote:
    return BucketQuote(Bucket(lower, upper), bid=bid, ask=ask, bid_size=50.0, ask_size=40.0)


class TestBucket:
    def test_rejects_empty_or_inverted(self) -> None:
        with pytest.raises(ValueError):
            Bucket(5.0, 5.0)
        with pytest.raises(ValueError):
            Bucket(6.0, 5.0)


class TestBucketQuote:
    def test_mid(self) -> None:
        q = _quote(0.0, 1.0, bid=0.20, ask=0.30)
        assert q.mid == pytest.approx(0.25)

    @pytest.mark.parametrize(("bid", "ask"), [(0.4, 0.3), (-0.1, 0.3), (0.2, 1.1)])
    def test_rejects_bad_prices(self, bid: float, ask: float) -> None:
        with pytest.raises(ValueError):
            _quote(0.0, 1.0, bid=bid, ask=ask)

    def test_rejects_negative_size(self) -> None:
        with pytest.raises(ValueError):
            BucketQuote(Bucket(0.0, 1.0), 0.1, 0.2, bid_size=-1.0, ask_size=1.0)


class TestMarketSnapshot:
    def _snap(self) -> MarketSnapshot:
        return MarketSnapshot(
            market_id="m1",
            city="X",
            target_local_date=date(2024, 1, 2),
            known_at=T0,
            quotes=(_quote(None, 10.0), _quote(10.0, 12.0), _quote(12.0, None)),
        )

    def test_overround(self) -> None:
        s = self._snap()
        assert s.overround == pytest.approx(3 * 0.25 - 1.0)

    def test_requires_quotes(self) -> None:
        with pytest.raises(ValueError):
            MarketSnapshot("m", "X", date(2024, 1, 2), T0, ())


class TestKnownAt:
    """A snapshot's ``known_at`` must be timezone-aware UTC."""

    @pytest.mark.parametrize(
        "known_at",
        [datetime(2024, 1, 1, 12), datetime(2024, 1, 1, tzinfo=timezone(timedelta(hours=-5)))],
    )
    def test_naive_and_non_utc_rejected(self, known_at: datetime) -> None:
        with pytest.raises(ValueError):
            MarketSnapshot("m", "X", date(2024, 1, 2), known_at, (_quote(None, 1.0),))


@pytest.mark.parametrize("price,size", [(0.0, 1.0), (1.0, 1.0), (0.5, 0.0)])
def test_book_level_rejects_bad_values(price: float, size: float) -> None:
    with pytest.raises(ValueError):
        BookLevel(price, size)


def test_all_schemas_are_frozen() -> None:
    for cls in (Bucket, BucketQuote, MarketSnapshot, BookLevel):
        assert dataclasses.is_dataclass(cls)
        assert cls.__dataclass_params__.frozen  # type: ignore[attr-defined]
