"""Forecast-free controls: market favourite and price-matched legs."""

from __future__ import annotations

import numpy as np
import pytest

from weather_pm_quant.backtest.control import (
    favourite_control,
    paired_difference,
    price_matched_control,
)
from weather_pm_quant.companion import control as demo
from weather_pm_quant.companion.registry import CompanionSettings

DATES = [1, 1, 1, 2, 2]
ASKS = [0.2, 0.5, 0.3, 0.6, 0.1]
ENTRIES = np.array([0, 4], dtype=np.intp)


def test_favourite_hand_case() -> None:
    assert favourite_control(DATES, ASKS, ENTRIES).tolist() == [1, 3]


def test_favourite_ties_take_the_lowest_index_and_skip_dates_without_entries() -> None:
    got = favourite_control([2, 2, 1, 1], [0.7, 0.7, 0.4, 0.9], np.array([1], dtype=np.intp))
    assert got.tolist() == [0]


def test_matched_hand_case() -> None:
    assert price_matched_control(DATES, ASKS, ENTRIES).tolist() == [2, 3]


def test_matched_control_is_never_another_entry() -> None:
    got = price_matched_control([1, 1, 1], [0.30, 0.31, 0.50], np.array([0, 1], dtype=np.intp))
    assert got.tolist() == [2, 2]


def test_matched_entry_alone_on_its_date_has_no_control() -> None:
    got = price_matched_control([1, 1, 2], [0.2, 0.5, 0.4], np.array([0, 2], dtype=np.intp))
    assert got.tolist() == [1, -1]


def test_matched_ties_in_price_distance_take_the_lowest_index() -> None:
    # |0.4 - 0.3| and |0.2 - 0.3| differ in the last floating-point bit.
    got = price_matched_control([1, 1, 1], [0.4, 0.3, 0.2], np.array([1], dtype=np.intp))
    assert got.tolist() == [0]


def test_paired_difference_averages_by_date_and_ignores_missing_controls() -> None:
    # Date 1: entries 0, 1 (gains 0.5, -0.5), control 2 (gain 0.5): difference -0.5.
    # Date 2: entry 3 (gain 0.5), control 4 (gain -0.5): difference 1.0.
    # Date 3: entry 5 has no control and the date drops out, whatever the last leg holds.
    dates = [1, 1, 1, 2, 2, 3]
    y = [1.0, 0.0, 1.0, 1.0, 0.0, 1.0]
    ask = [0.4] * 6
    fee = [0.1] * 6
    res = paired_difference(
        dates,
        y,
        ask,
        fee,
        np.array([0, 1, 3, 5], dtype=np.intp),
        np.array([2, 2, 4, -1], dtype=np.intp),
        n_boot=50,
        seed=0,
    )
    assert res["diff"] == pytest.approx(0.25)
    assert res["n_dates"] == 2
    assert -0.5 - 1e-12 <= res["ci_low"] <= res["ci_high"] <= 1.0 + 1e-12


def test_paired_difference_needs_a_shared_date() -> None:
    none = np.array([-1], dtype=np.intp)
    with pytest.raises(ValueError):
        paired_difference(
            [1], [1.0], [0.4], [0.0], np.array([0], dtype=np.intp), none, n_boot=10, seed=0
        )


def test_controls_locate_edge() -> None:
    res = demo.run(CompanionSettings())
    forecast, price = res["forecast_edge"], res["price_edge"]
    assert forecast["diff_matched_ci"][0] > 0.0
    assert forecast["diff_matched_expected"] > 0.05
    lo, hi = forecast["diff_matched_ci"]
    assert lo <= forecast["diff_matched_expected"] <= hi
    assert forecast["favourite_expected_gap"] < 0.0
    assert price["favourite_gap_ci"][0] > 0.0
    for r in (forecast, price):
        lo, hi = r["favourite_gap_ci"]
        assert lo <= r["favourite_expected_gap"] <= hi
    # price_edge diff_matched is reported, not asserted.
    assert np.isfinite(price["diff_matched"])
