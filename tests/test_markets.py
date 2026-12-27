"""Tests for the bucket probabilities and the de-vig methods."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from weather_pm_quant.markets import (
    devig_multiplicative,
    devig_power,
    normal_bucket_probs,
    power_exponent,
)
from weather_pm_quant.schemas import Bucket


def test_normal_bucket_probs_sum_to_one_and_match_cdf() -> None:
    edges = [8.0, 9.0, 10.0, 11.0, 12.0]
    grid = [Bucket(lo, up) for lo, up in zip([None, *edges], [*edges, None], strict=True)]
    p = normal_bucket_probs(grid, mean=10.3, sd=1.5)
    assert p.sum() == pytest.approx(1.0, abs=1e-12)
    assert p[0] == pytest.approx(norm.cdf(8.0, 10.3, 1.5))
    assert p[2] == pytest.approx(norm.cdf(10.0, 10.3, 1.5) - norm.cdf(9.0, 10.3, 1.5))
    assert p[-1] == pytest.approx(norm.sf(12.0, 10.3, 1.5))
    with pytest.raises(ValueError):
        normal_bucket_probs(grid, mean=0.0, sd=0.0)


TRUE_P = np.array([0.05, 0.20, 0.50, 0.20, 0.05])


class TestDevig:
    """Judged only by round-trip recovery of known probabilities on textbook books."""

    def test_multiplicative_round_trip(self) -> None:
        for overround in (0.0, 0.03, 0.10, 0.25):
            book = TRUE_P * (1.0 + overround)
            assert np.allclose(devig_multiplicative(book), TRUE_P, atol=1e-12)

    def test_power_round_trip(self) -> None:
        # a book distorted as q = p**(1/k) with k > 1 is over-round; k is recovered exactly
        for k in (1.0, 1.1, 1.3, 2.0):
            book = TRUE_P ** (1.0 / k)
            assert book.sum() >= 1.0 - 1e-12
            assert np.allclose(devig_power(book), TRUE_P, atol=1e-9)
            assert power_exponent(book) == pytest.approx(k, rel=1e-9)

    def test_power_handles_underround(self) -> None:
        book = TRUE_P**1.2
        assert book.sum() < 1.0
        assert np.allclose(devig_power(book), TRUE_P, atol=1e-9)

    def test_outputs_are_distributions(self) -> None:
        book = np.array([0.0, 0.02, 0.31, 0.44, 0.31, 0.02, 0.0])
        for fn in (devig_multiplicative, devig_power):
            p = fn(book)
            assert p.sum() == pytest.approx(1.0, abs=1e-9)
            assert np.all(p >= 0.0)

    def test_zero_prices_stay_zero_and_never_hit_a_log(self) -> None:
        book = np.array([0.0, 0.1, 0.5, 0.5, 0.0])
        with np.errstate(all="raise"):
            for fn in (devig_multiplicative, devig_power):
                p = fn(book)
                assert p[0] == 0.0 and p[-1] == 0.0

    def test_methods_differ_when_the_distortion_is_not_multiplicative(self) -> None:
        book = TRUE_P ** (1.0 / 1.3)
        err_mult = np.abs(devig_multiplicative(book) - TRUE_P).max()
        err_pow = np.abs(devig_power(book) - TRUE_P).max()
        assert err_pow < 1e-9 < err_mult

    @pytest.mark.parametrize("fn", [devig_multiplicative, devig_power])
    def test_rejects_invalid_books(self, fn) -> None:  # type: ignore[no-untyped-def]
        with pytest.raises(ValueError):
            fn(np.array([0.0, 0.0, 0.0]))
        with pytest.raises(ValueError):
            fn(np.array([0.5, -0.1, 0.6]))
        with pytest.raises(ValueError):
            fn(np.array([0.5, 1.2]))

    def test_power_rejects_single_priced_bucket(self) -> None:
        with pytest.raises(ValueError):
            devig_power(np.array([0.0, 0.7, 0.0]))
