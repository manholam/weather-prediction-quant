"""Wilson interval, Benjamini-Hochberg, the max-statistic hurdle and the screening demo."""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
import pytest

from weather_pm_quant.companion import multiplicity as demo
from weather_pm_quant.companion.registry import DEMOS, CompanionSettings
from weather_pm_quant.evaluation import (
    benjamini_hochberg,
    empirical_max_null,
    max_stat_fwer,
    max_stat_hurdle,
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


def test_hurdle_m1() -> None:
    assert max_stat_hurdle(1) == 0.0


def test_hurdle_value() -> None:
    assert max_stat_hurdle(500) == np.sqrt(2 * np.log(500))


def test_max_stat_fwer_matches_monte_carlo() -> None:
    f = max_stat_fwer(500)
    rate = np.mean(empirical_max_null(500, 4000, 0) > max_stat_hurdle(500))
    assert abs(rate - f) < 3 * np.sqrt(f * (1 - f) / 4000)


def test_one_sided_fwer_is_smaller() -> None:
    assert max_stat_fwer(500, two_sided=False) < max_stat_fwer(500)


@pytest.fixture(scope="module")
def funnel() -> dict[str, Any]:
    return demo.run(CompanionSettings(mult_reps=50))


def test_funnel_kills_false_and_keeps_true(funnel: dict[str, Any]) -> None:
    null = funnel["null_pass_mean"]
    assert all(a >= b for a, b in pairwise(null))
    assert funnel["null_pass_final_mean"] < 0.5
    assert abs(funnel["null_pass_raw_mean"] - 490 * 0.05) <= 5
    assert funnel["planted_kept_final_mean"] >= 5


def test_demo_is_registered() -> None:
    assert [d.figure for d in DEMOS if d.key == "multiplicity"] == ["multiplicity.png"]
