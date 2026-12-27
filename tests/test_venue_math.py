"""Hand-worked cases: settlement buckets, quotes, taker fee, ladder walking and bucket scores."""

from __future__ import annotations

import math

import pytest

from weather_pm_quant.backtest.ladder import (
    LadderBuy,
    NotEnoughDepth,
    buy_contracts,
    buy_stake,
    taker_fee,
)
from weather_pm_quant.evaluation import (
    brier_score_categorical,
    log_score_categorical,
    mean_by_complete_date,
    minimum_detectable_difference,
)
from weather_pm_quant.markets import (
    market_probs,
    overround,
    settlement_bucket_probs,
    to_settlement_unit,
)
from weather_pm_quant.schemas import BookLevel

NAN = float("nan")
LEVELS = (BookLevel(0.20, 3.0), BookLevel(0.30, 10.0))


class TestSettlement:
    def test_fahrenheit_two_degree_buckets(self) -> None:
        # Edges 69.5 and 71.5, so z = -0.75 and 0.25.
        probs = settlement_bucket_probs([None, 70, 72], [69, 71, None], mean=71.0, sd=2.0)
        assert probs == pytest.approx([0.2266274, 0.3720789, 0.4012937], abs=1e-7)
        assert probs.sum() == pytest.approx(1.0, abs=1e-12)

    def test_celsius_one_degree_buckets(self) -> None:
        # Edges 19.5 and 20.5, so z = -0.5 and 0.5.
        probs = settlement_bucket_probs([NAN, 20, 21], [19, 20, NAN], mean=20.0, sd=1.0)
        assert probs == pytest.approx([0.3085375, 0.3829249, 0.3085375], abs=1e-7)

    def test_unit_conversion_applies_to_mean_and_spread(self) -> None:
        assert to_settlement_unit(20.0, 1.0, "F") == pytest.approx((68.0, 1.8))
        assert to_settlement_unit(20.0, 1.0, "C") == (20.0, 1.0)
        with pytest.raises(ValueError, match="unit"):
            to_settlement_unit(20.0, 1.0, "K")

    def test_gaps_are_rejected(self) -> None:
        with pytest.raises(ValueError, match="tile"):
            settlement_bucket_probs([None, 71], [69, None], mean=70.0, sd=1.0)
        with pytest.raises(ValueError, match="tile"):
            settlement_bucket_probs([60, 70], [69, None], mean=70.0, sd=1.0)


class TestQuotes:
    def test_absent_bid_is_zero_and_mids_are_normalised(self) -> None:
        bid, ask = [NAN, 0.40, 0.50], [0.02, 0.44, 0.58]
        assert market_probs(bid, ask) == pytest.approx([0.01 / 0.97, 0.42 / 0.97, 0.54 / 0.97])
        assert overround(bid, ask) == pytest.approx(-0.03)

    def test_absent_ask_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="ask"):
            market_probs([0.1, 0.2], [NAN, 0.3])


class TestLadder:
    def test_fee_is_rate_p_one_minus_p_per_contract(self) -> None:
        assert taker_fee(0.2, 1.0, 0.05) == pytest.approx(0.008)
        assert taker_fee(0.5, 4.0, 0.05) == pytest.approx(0.05)

    def test_buying_contracts_walks_the_levels(self) -> None:
        fill = buy_contracts(LEVELS, 5.0, 0.05)
        assert isinstance(fill, LadderBuy)
        assert fill.contracts == 5.0
        assert fill.average_price == pytest.approx(0.24)  # 3 at 0.20 and 2 at 0.30
        assert fill.fee == pytest.approx(3 * 0.008 + 2 * 0.0105)
        assert fill.cost == pytest.approx(1.245)

    def test_not_enough_depth_reports_what_the_book_holds(self) -> None:
        assert buy_contracts(LEVELS, 14.0, 0.05) == NotEnoughDepth(13.0)
        assert buy_contracts((), 1.0, 0.05) == NotEnoughDepth(0.0)

    def test_buying_a_stake_spends_it_including_the_fee(self) -> None:
        fill = buy_stake(LEVELS, 1.245, 0.05)
        assert isinstance(fill, LadderBuy)
        assert fill.contracts == pytest.approx(5.0)
        assert fill.cost == pytest.approx(1.245)
        assert fill.average_price == pytest.approx(0.24)
        assert buy_stake(LEVELS, 100.0, 0.05) == NotEnoughDepth(13.0)

    @pytest.mark.parametrize("size", [0.0, -1.0])
    def test_size_must_be_positive(self, size: float) -> None:
        with pytest.raises(ValueError):
            buy_contracts(LEVELS, size, 0.05)
        with pytest.raises(ValueError):
            buy_stake(LEVELS, size, 0.05)


class TestBucketScores:
    def test_brier_is_summed_over_the_buckets(self) -> None:
        assert brier_score_categorical([[0.2, 0.5, 0.3]], [1]) == pytest.approx([0.38])

    def test_log_score_floor(self) -> None:
        score = log_score_categorical([[0.0, 1.0]], [0], eps=0.001)
        assert score == pytest.approx([-math.log(0.001)])

    def test_brier_rejects_bad_input(self) -> None:
        with pytest.raises(ValueError):
            brier_score_categorical([[0.2, 0.2]], [0])
        with pytest.raises(ValueError):
            brier_score_categorical([[0.5, 0.5]], [2])

    def test_only_complete_dates_are_averaged(self) -> None:
        dates, means = mean_by_complete_date(
            dates=[2, 1, 1, 1, 2], groups=["a", "a", "b", "c", "b"], values=[9, 1, 2, 6, 9], n=3
        )
        assert dates.tolist() == [1]
        assert means.tolist() == [3.0]

    def test_a_repeated_group_on_a_date_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="twice"):
            mean_by_complete_date([1, 1], ["a", "a"], [1.0, 2.0], n=2)

    def test_minimum_detectable_difference(self) -> None:
        # t(0.975, 51) + t(0.80, 51) standard errors.
        assert minimum_detectable_difference(1.0, 52) == pytest.approx(2.8565, abs=2e-3)
