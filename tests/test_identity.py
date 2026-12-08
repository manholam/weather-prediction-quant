"""Edge identity, per-dollar decomposition, hit-rate sample size and price bins."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from weather_pm_quant.backtest.identity import (
    edge_identity,
    hit_rate_sample_size,
    hit_vs_ask_bins,
    per_dollar_decomposition,
)
from weather_pm_quant.companion import edge_identity as demo
from weather_pm_quant.companion.registry import CompanionSettings
from weather_pm_quant.evaluation import wilson_interval


def _random(seed: int = 1, n: int = 500) -> tuple[Any, Any, Any]:
    rng = np.random.default_rng(seed)
    ask = rng.uniform(0.1, 0.9, size=n)
    y = rng.integers(0, 2, size=n).astype(float)
    return y, ask, rng.uniform(0.0, 0.03, size=n)


def test_identity_exact() -> None:
    y, q, f = _random()
    res = edge_identity(y, q, f)
    assert res.gap == pytest.approx(y.mean() - q.mean() - f.mean(), abs=1e-12)
    assert (res.hit, res.ask, res.fee) == pytest.approx((y.mean(), q.mean(), f.mean()), abs=1e-12)


def test_per_dollar_exact() -> None:
    y, q, f = _random(2)
    res = per_dollar_decomposition(y, q, f)
    direct = np.mean((y - q - f) / q)
    assert res.mean_return == pytest.approx(direct, abs=1e-12)
    assert res.price_term + res.cov_term == pytest.approx(direct, abs=1e-12)
    assert res.gbar_over_qbar + res.jensen_term == pytest.approx(res.price_term, abs=1e-12)
    assert res.gbar_over_qbar == pytest.approx(np.mean(y - q - f) / q.mean(), abs=1e-12)


def test_jensen_zero_at_constant_price() -> None:
    y, _, f = _random(3)
    res = per_dollar_decomposition(y, np.full(y.size, 0.37), f)
    assert res.jensen_term == pytest.approx(0.0, abs=1e-12)
    assert res.cov_term == pytest.approx(0.0, abs=1e-12)


def test_sample_size_textbook() -> None:
    n = hit_rate_sample_size(0.5, 0.05)
    assert 615 <= n <= 625
    # Four times the entries for half the lift, near enough.
    assert hit_rate_sample_size(0.5, 0.025) / n == pytest.approx(4.0, abs=0.05)


@pytest.mark.parametrize(("pi0", "delta"), [(0.0, 0.1), (0.5, 0.0), (0.95, 0.1)])
def test_sample_size_rejects_impossible_rates(pi0: float, delta: float) -> None:
    with pytest.raises(ValueError):
        hit_rate_sample_size(pi0, delta)


def test_hit_vs_ask_bins_partition_the_entries_by_price() -> None:
    y, ask, _ = _random(4)
    ask = np.round(ask, 2)  # ties, as on a tick grid
    bins = hit_vs_ask_bins(y, ask)
    assert len(bins) == 5
    assert sum(b["n"] for b in bins) == y.size
    assert [b["mean_ask"] for b in bins] == sorted(b["mean_ask"] for b in bins)
    edges = np.quantile(ask, [0.0, 0.2])
    first = ask < edges[1]
    assert bins[0]["n"] == first.sum()
    assert bins[0]["hit"] == pytest.approx(y[first].mean())
    lo, hi = wilson_interval(int(y[first].sum()), int(first.sum()))
    assert (bins[0]["wilson_lo"], bins[0]["wilson_hi"]) == (lo, hi)


def test_hit_vs_ask_bins_drop_empty_bins_at_a_single_price() -> None:
    bins = hit_vs_ask_bins([1, 0, 1], [0.5, 0.5, 0.5])
    assert [b["n"] for b in bins] == [3]


def test_planted_gap_recovered() -> None:
    res = demo.run(CompanionSettings())
    planted, null = res["planted"], res["null"]
    assert abs(planted["gap"] - planted["expected_gap"]) <= 2.5 * planted["gap_se"]
    assert planted["gap_ci"][0] > 0.0
    assert null["gap_ci"][0] < 0.0
    assert null["expected_gap"] < 0.0
