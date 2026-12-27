"""Wilson interval, Benjamini-Hochberg and Holm."""

from __future__ import annotations

import numpy as np
import pytest

from weather_pm_quant.evaluation import (
    benjamini_hochberg,
    holm_bonferroni,
    wilson_interval,
)


def test_wilson_known_value() -> None:
    assert wilson_interval(8, 10) == pytest.approx((0.4902, 0.9433), abs=1e-3)


def test_wilson_edges() -> None:
    assert wilson_interval(0, 0) == (0.0, 1.0)
    low, high = wilson_interval(10, 10)
    assert high == 1.0 and low < 1.0
    for n in range(201):
        for wins in range(n + 1):
            lo, hi = wilson_interval(wins, n)
            assert 0.0 <= lo <= hi <= 1.0


def test_wilson_rejects_impossible_counts() -> None:
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def test_bh_textbook() -> None:
    p = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    assert benjamini_hochberg(p, q=0.05).tolist() == [True, True] + [False] * 8


def test_bh_steps_up_and_keeps_input_order() -> None:
    # 0.04 misses its own threshold (0.033) but is carried by the largest p passing 0.05.
    assert benjamini_hochberg([0.045, 0.01, 0.04], q=0.05).tolist() == [True, True, True]
    assert benjamini_hochberg([0.5, 0.001], q=0.05).tolist() == [False, True]


def test_bh_no_rejection() -> None:
    assert not benjamini_hochberg(np.full(20, 0.9)).any()


def test_holm_textbook() -> None:
    # thresholds 0.05/4, 0.05/3, 0.05/2: the third smallest fails, so it and the rest stay
    mask = holm_bonferroni([0.03, 0.01, 0.04, 0.005], alpha=0.05)
    assert mask.tolist() == [False, True, False, True]


@pytest.mark.parametrize("fn", [benjamini_hochberg, holm_bonferroni])
def test_rejects_values_outside_the_unit_interval(fn) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(ValueError):
        fn([0.5, 1.5])
