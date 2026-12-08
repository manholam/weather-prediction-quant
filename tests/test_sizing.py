"""Size curve on a depth ladder: closed-form cases, a hand panel and the demo."""

from __future__ import annotations

import numpy as np
import pytest

from weather_pm_quant.backtest.sizing import curve_extrema, expected_pnl_curve, size_curve
from weather_pm_quant.companion import sizing as demo
from weather_pm_quant.companion.registry import CompanionSettings
from weather_pm_quant.schemas import BookLevel

LADDER = (BookLevel(0.50, 100.0), BookLevel(0.60, 100.0), BookLevel(0.70, 100.0))
STAKES = np.arange(0.0, 181.0, 5.0)


def _at(curve: np.ndarray, stake: float) -> float:
    return float(curve[np.flatnonzero(stake == STAKES)[0]])


def test_expected_curve_closed_form() -> None:
    curve = expected_pnl_curve(LADDER, 0.6, 0.0, STAKES)
    assert _at(curve, 50.0) == pytest.approx(10.0, abs=1e-9)
    flat = curve[(STAKES >= 50.0) & (STAKES <= 110.0)]
    np.testing.assert_allclose(flat, 10.0, rtol=0.0, atol=1e-9)
    assert _at(curve, 180.0) == pytest.approx(0.0, abs=1e-9)
    assert curve_extrema(STAKES, curve) == (50.0, 180.0)


def test_s0_none_when_book_exhausted() -> None:
    stakes = np.arange(0.0, 401.0, 5.0)  # runs well past the whole book (180 dollars)
    curve = expected_pnl_curve(LADDER, 0.9, 0.0, stakes)
    assert curve_extrema(stakes, curve) == (180.0, None)


def test_size_curve_hand_panel() -> None:
    ladders = [(BookLevel(0.50, 100.0),)] * 3
    stakes = [0.0, 25.0, 50.0]
    res = size_curve(ladders, [1, 1, 0], [1, 1, 2], 0.0, stakes, n_boot=200, seed=0)
    # Each winner makes +s and the loser -s, so the total is s.
    np.testing.assert_allclose(res.total_pnl, [0.0, 25.0, 50.0])
    assert (res.s_star, res.s0) == (50.0, None)
    # Date totals are 2s and -s; two draws give 4s, s or -2s, and the 5% quantile is -2s.
    np.testing.assert_allclose(res.lb_curve, [0.0, -50.0, -100.0])
    assert res.s_lb == 0.0
    assert res.s_star_ci == (0.0, 50.0)


def test_size_curve_with_one_date_has_a_degenerate_bootstrap() -> None:
    res = size_curve([LADDER, LADDER], [1, 0], [5, 5], 0.02, STAKES, n_boot=20, seed=1)
    np.testing.assert_allclose(res.lb_curve, res.total_pnl)
    assert res.s_star_ci == (res.s_star, res.s_star)


def test_size_curve_rejects_misaligned_inputs() -> None:
    with pytest.raises(ValueError):
        size_curve([LADDER], [1, 0], [1, 2], 0.0, STAKES, n_boot=10, seed=0)


def test_lower_bound_sizing_is_conservative() -> None:
    res = demo.run(CompanionSettings())
    assert res["s_lb"] <= res["s_star"]
    lo, hi = res["s_star_ci"]
    assert lo <= res["s_star_true"] <= hi
    assert res["s0_true"] is not None
    assert res["s0"] is not None
    assert res["s_star_true"] > 0.0
    assert res["s_lb"] > 0.0
    assert res["lb_at_s_lb"] > 0.0
    assert res["s0_true"] > res["s_star_true"]
