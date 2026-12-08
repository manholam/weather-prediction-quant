"""Brier skill against the market and walk-forward log-odds recalibration."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.special import expit

from weather_pm_quant.companion import market_skill as demo
from weather_pm_quant.companion.registry import CompanionSettings
from weather_pm_quant.evaluation.market_skill import (
    brier_gain,
    bss_vs_market,
    fit_logistic,
    reliability_slope,
    walk_forward_recalibration,
)


def test_brier_gain_paired_identity() -> None:
    rng = np.random.default_rng(1)
    p, q = rng.uniform(size=300), rng.uniform(size=300)
    y = rng.integers(0, 2, size=300)
    expected = np.mean((q - y) ** 2) - np.mean((p - y) ** 2)
    assert np.mean(brier_gain(p, q, y)) == pytest.approx(expected, abs=1e-12)
    assert bss_vs_market(p, q, y) == pytest.approx(
        1.0 - np.sum((p - y) ** 2) / np.sum((q - y) ** 2), abs=1e-12
    )


def test_fit_logistic_solves_the_score_equations() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=(5000, 2))
    y = (rng.uniform(size=5000) < expit(0.3 + x @ np.array([1.0, -0.5]))).astype(float)
    coef = fit_logistic(x, y)
    design = np.column_stack([np.ones(5000), x])
    assert coef.shape == (3,)
    assert np.abs(design.T @ (expit(design @ coef) - y) / 5000).max() < 1e-6


def test_reliability_slope_recovers_planted_overconfidence() -> None:
    rng = np.random.default_rng(3)
    eta = rng.normal(size=40_000)
    y = (rng.uniform(size=eta.size) < expit(eta)).astype(float)
    _, b = reliability_slope(expit(1.5 * eta), y)
    assert b == pytest.approx(1.0 / 1.5, abs=0.05)


def _synthetic(seed: int = 4) -> tuple[Any, Any, Any, Any]:
    """100 days, 10 legs a day, settling the next day; dates are day numbers from 0."""
    rng = np.random.default_rng(seed)
    date = np.repeat(np.arange(100), 10)
    features = rng.normal(size=(date.size, 1))
    y = (rng.uniform(size=date.size) < expit(features[:, 0])).astype(float)
    return date, date + 1, y, features


def test_training_excludes_legs_unsettled_at_refit() -> None:
    date, settle, y, features = _synthetic()
    r = 60  # the third grid date, first_date + 2 * 30
    # Entered well before the refit (also before r - purge_days) but settled after it.
    late = (date >= 45) & (date < 50)
    settle = np.where(late, r + 5, settle)
    y = np.where(late, 1.0, y)
    features = np.where(late[:, None], -3.0, features)

    res = walk_forward_recalibration(date, settle, y, features, purge_days=4, min_train=200)

    assert res.windows[0].refit_date == 30
    for w in res.windows:
        assert w.max_train_settle <= w.refit_date - 4
        assert w.n_train == int((settle <= w.refit_date - 4).sum())
    window = next(w for w in res.windows if w.refit_date == r)
    train = settle <= r - 4
    assert not (train & late).any()
    assert window.coef == pytest.approx(tuple(fit_logistic(features[train], y[train])), abs=1e-8)


def test_grid_dates_without_enough_training_rows_are_skipped() -> None:
    date, settle, y, features = _synthetic()
    res = walk_forward_recalibration(date, settle, y, features, min_train=400)
    # Day 30 has 270 settled rows (< 400), so the first fit is at day 60.
    assert [w.refit_date for w in res.windows] == [60, 90]
    assert np.array_equal(res.scored, date >= 60)
    assert np.isnan(res.p_recal[~res.scored]).all()
    assert np.isfinite(res.p_recal[res.scored]).all()
    first = res.windows[0]
    rows = (date >= 60) & (date < 90)
    expected = expit(first.coef[0] + features[rows] @ np.array(first.coef[1:]))
    assert res.p_recal[rows] == pytest.approx(expected, abs=1e-12)


def test_prediction_invariant_to_future_outcomes() -> None:
    date, settle, y, features = _synthetic()
    base = walk_forward_recalibration(date, settle, y, features)
    r = base.windows[0].refit_date
    future = settle > r - 4
    assert (future & (date < r)).any()
    flipped = walk_forward_recalibration(date, settle, np.where(future, 1.0 - y, y), features)
    rows = (date >= r) & (date < r + 30)
    assert rows.any()
    np.testing.assert_array_equal(flipped.p_recal[rows], base.p_recal[rows])


def test_planted_resolution_is_detected() -> None:
    res = demo.run(CompanionSettings())
    planted, null = res["planted"], res["null"]
    assert planted["gain_vs_market_recal_ci"][0] > 0.0
    assert 0.80 <= planted["slope_recal"] <= 1.20
    assert planted["slope_raw"] < 0.75
    # Covering zero or entirely below it: either way the lower end is not above zero.
    assert null["gain_vs_market_recal_ci"][0] <= 0.0
    assert res["first_refit_day"] == 60
