"""Tests for the synthetic leg panel, ladder walk and generic entry rule."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit
from scipy.stats import norm

from weather_pm_quant.backtest.ladder import walk_ladder
from weather_pm_quant.companion.strategy import select_entries
from weather_pm_quant.schemas import BookLevel
from weather_pm_quant.synthetic.legs import LegPanelConfig, fair_probability, generate_legs

LADDER = [BookLevel(0.50, 100), BookLevel(0.60, 100), BookLevel(0.70, 100)]


def test_shapes_and_cell_names() -> None:
    p = generate_legs(LegPanelConfig())
    assert len(p.ask) == 400 * 6
    assert list(p.cell[:6]) == [f"cell_{k:03d}" for k in range(6)]
    assert len(set(p.date[:6])) == 1
    assert len(set(p.date)) == 400
    assert p.ladder_price.shape == (2400, 6)


def test_q_fair_matches_quadrature() -> None:
    m = np.array([-2.0, 0.0, 1.5])
    got = fair_probability(m, 0.6)
    for mi, g in zip(m, got, strict=True):
        ref, _ = quad(lambda u, mi=mi: expit(mi + u) * norm.pdf(u, scale=0.6), -np.inf, np.inf)
        assert abs(g - ref) < 1e-6
    assert np.allclose(fair_probability(m, 0.0), expit(m), rtol=0, atol=1e-15)


def test_market_is_calibrated_given_its_information() -> None:
    p = generate_legs(LegPanelConfig(info_sd=0.6, n_days=4000))
    edges = np.quantile(p.market_p, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(edges, p.market_p, side="right") - 1, 0, 9)
    for b in range(10):
        sel = idx == b
        assert abs(p.true_p[sel].mean() - p.market_p[sel].mean()) < 0.01


def test_efficient_market_true_equals_fair() -> None:
    p = generate_legs(LegPanelConfig(info_sd=0.0, price_bias=1.0))
    assert np.allclose(p.true_p, p.market_p)


def test_stale_fraction_leaves_stream0_columns_identical() -> None:
    a = generate_legs(LegPanelConfig(stale_fraction=0.0))
    b = generate_legs(LegPanelConfig(stale_fraction=0.15))
    assert np.array_equal(a.true_p, b.true_p)
    assert np.array_equal(a.model_p, b.model_p)
    assert np.array_equal(a.outcome, b.outcome)


def test_fresh_legs_have_fresh_ask() -> None:
    p = generate_legs(LegPanelConfig(stale_fraction=0.15))
    fresh = p.book_age_min < 30
    assert fresh.any() and (~fresh).any()
    assert np.array_equal(p.ask[fresh], p.fresh_ask[fresh])


def test_ladder_monotone_and_sized() -> None:
    p = generate_legs(LegPanelConfig())
    d = np.diff(p.ladder_price, axis=1)
    assert (d >= 0).all()
    cap = 1.0 - p.config.tick
    below = p.ladder_price[:, :-1] < cap - 1e-12
    assert (d[below] > 0).all()
    assert (p.ladder_size == 50.0).all()


def test_walk_ladder_hand_case() -> None:
    assert walk_ladder(LADDER, 50, 0.0) == (100.0, 50.0)
    assert walk_ladder(LADDER, 80, 0.0) == (150.0, 80.0)
    assert walk_ladder(LADDER, 180, 0.0) == (300.0, 180.0)
    assert walk_ladder(LADDER, 51, 0.02) == pytest.approx((100.0, 51.0))
    assert walk_ladder(LADDER, 500, 0.02) == pytest.approx((300.0, 183.6))


def test_stake_beyond_ladder_buys_whole_book() -> None:
    assert walk_ladder(LADDER, 500, 0.0) == (300.0, 180.0)


def test_select_entries_rule() -> None:
    mp = np.array([0.60, 0.55, 0.40])
    ask = np.array([0.50, 0.50, 0.50])
    assert list(select_entries(mp, ask, 0.02)) == [0, 1]
    elig = np.array([True, False, True])
    assert list(select_entries(mp, ask, 0.02, eligible=elig)) == [0]
    # The fee alone decides this leg: edge 0.025 with it, 0.035 without.
    assert list(select_entries(np.array([0.535]), np.array([0.5]), 0.02)) == []
    assert list(select_entries(np.array([0.535]), np.array([0.5]), 0.0)) == [0]
