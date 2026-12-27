"""Brier scores of a lopsided book against values worked out by hand.

The books are unequal, the settled bucket is off centre and the forecast mean is off centre, so
reversing the buckets of the market probabilities, the forecast probabilities or the outcome
changes a score.
"""

from __future__ import annotations

import itertools
import math
from datetime import date, timedelta

import pandas as pd
import pytest

from weather_pm_quant.ingest.market_slice import (
    COLUMNS,
    MarketSlice,
    decision_time,
    validate_market_slice,
)
from weather_pm_quant.studies import market_comparison as mc

DAYS = [date(2030, 1, 1) + timedelta(days=i) for i in range(6)]
# Mid price of each bucket; the first has no bid, so its mid is half its ask.
MIDS = [0.01, 0.04, 0.06, 0.07, 0.20, 0.25, 0.18, 0.10, 0.06, 0.04, 0.02]
SETTLED = 7
SD = 1.7
# Bucket 0 is "10 C or below", bucket i is 10 + i C, bucket 10 is "20 C or above".
UPPER_EDGES = [10.5 + i for i in range(10)]


def _mean(k: int) -> float:
    return 16.2 + 0.3 * k


def _slice() -> MarketSlice:
    events, books = [], []
    for day in DAYS:
        for i, mid in enumerate(MIDS):
            low = None if i == 0 else 10 + i
            high = None if i == 10 else 10 + i
            events.append(("London", day, i, low, high, "C", i == SETTLED, 0.05, True))
            bid, size = (None, None) if i == 0 else (mid - 0.005, 50.0)
            ask = 0.02 if i == 0 else mid + 0.005
            books.append(("London", day, i, 0, bid, size, ask, 100.0, 1))
    frame = pd.DataFrame(events, columns=COLUMNS["events"])
    for column in ("lowest_degree", "highest_degree"):
        frame[column] = frame[column].astype("Int64")
    held = pd.DataFrame(books, columns=COLUMNS["books"])
    return MarketSlice(frame, held, held.rename(columns={"level": "hours_before"}))


def _forecasts() -> pd.DataFrame:
    rows = [
        ("London", day, model, _mean(k), sd, decision_time("London", day))
        for k, day in enumerate(DAYS)
        for model, sd in (("emos", SD), ("climatology", 4.0))
    ]
    return pd.DataFrame(rows, columns=list(mc.FORECAST_COLUMNS))


def _brier(probs: list[float]) -> float:
    return sum((p - (i == SETTLED)) ** 2 for i, p in enumerate(probs))


def _gaussian_buckets(mean: float, sd: float) -> list[float]:
    cdf = [0.5 * (1 + math.erf((x - mean) / (sd * math.sqrt(2)))) for x in UPPER_EDGES]
    cumulative = [0.0, *cdf, 1.0]
    return [b - a for a, b in itertools.pairwise(cumulative)]


def test_brier_scores_match_hand_computation() -> None:
    assert sum(MIDS) == pytest.approx(1.03)
    # A reversal keeps the sum of squares, so the settled price and its mirror must differ.
    assert MIDS[SETTLED] != MIDS[-1 - SETTLED]
    market = _brier([m / sum(MIDS) for m in MIDS])
    forecast = sum(_brier(_gaussian_buckets(_mean(k), SD)) for k in range(len(DAYS))) / len(DAYS)

    result = mc.score_comparison(mc.bucket_table(_slice(), _forecasts()), n_boot=50)

    assert result["brier"]["market"] == pytest.approx(market, abs=1e-12)
    assert result["brier"]["emos"] == pytest.approx(forecast, abs=1e-12)
    diff = result["primary_test"]["mean_diff_emos_minus_market"]
    assert diff == pytest.approx(forecast - market, abs=1e-12)


def test_the_hand_made_slice_is_valid() -> None:
    validate_market_slice(_slice())
