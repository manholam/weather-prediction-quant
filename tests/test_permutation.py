"""Day-swap, cluster-label and entry-shuffle permutation tests, and Holm-Bonferroni."""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from itertools import combinations, product

import numpy as np
import pytest
from numpy.typing import NDArray

from weather_pm_quant.evaluation import (
    PermutationResult,
    benjamini_hochberg,
    cluster_label_test,
    day_swap_test,
    entry_shuffle_test,
    holm_bonferroni,
)

# Three common days with unequal counts, plus day 9 on which only arm 1 trades.
TINY_A = {1: [3, 1], 2: [2], 5: [7, 4, 1], 9: [50]}  # arm 1
TINY_B = {1: [0], 2: [1, 1, 5], 5: [2, 0]}  # arm 0


def _table(
    a: dict[int, list[int]], b: dict[int, list[int]]
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    rows = [(v, 1, d) for d, vs in a.items() for v in vs]
    rows += [(v, 0, d) for d, vs in b.items() for v in vs]
    values, arm, day = zip(*rows, strict=True)
    return np.array(values, dtype=np.float64), np.array(arm), np.array(day)


def _enumerated_p(a: dict[int, list[int]], b: dict[int, list[int]]) -> Fraction:
    """Reference p-value in exact arithmetic: every whole-day swap of the common days."""
    days = sorted(set(a) & set(b))

    def diff(swaps: tuple[bool, ...]) -> Fraction:
        one: list[int] = []
        two: list[int] = []
        for d, swap in zip(days, swaps, strict=True):
            one += b[d] if swap else a[d]
            two += a[d] if swap else b[d]
        return Fraction(sum(one), len(one)) - Fraction(sum(two), len(two))

    observed = abs(diff((False,) * len(days)))
    patterns = list(product([False, True], repeat=len(days)))
    return Fraction(sum(abs(diff(s)) >= observed for s in patterns), len(patterns))


def _correlated_null(
    rng: np.random.Generator, days: int = 30
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """No arm difference; every arm-day has its own shock that all its entries share."""
    counts = rng.integers(2, 7, size=(2, days))
    shock = rng.standard_normal((2, days))
    arm = np.repeat(np.repeat([0, 1], days), counts.ravel())
    day = np.repeat(np.tile(np.arange(days), 2), counts.ravel())
    values = np.repeat(shock.ravel(), counts.ravel()) + 0.5 * rng.standard_normal(arm.size)
    return values, arm, day


@pytest.mark.parametrize("seed", range(8))
def test_exact_p_matches_full_enumeration(seed: int) -> None:
    rng = np.random.default_rng(seed)
    a = {d: rng.integers(0, 5, rng.integers(1, 4)).tolist() for d in range(5)}
    b = {d: rng.integers(0, 5, rng.integers(1, 4)).tolist() for d in range(5)}
    values, arm, day = _table(a, b)
    # Tenths are not exact in binary, so tied patterns differ by rounding. The reference works
    # on the integers, where ties are exact; the p-value does not change with the scale.
    res = day_swap_test(values / 10, arm, day, n_perm=None)
    assert res.p_value == float(_enumerated_p(a, b))
    assert res.n_perm == 2**5 - 1


def test_one_arm_days_are_dropped_and_counted() -> None:
    res = day_swap_test(*_table(TINY_A, TINY_B), n_perm=None)
    assert (res.n_days, res.n_days_dropped) == (3, 1)
    assert res.statistic == pytest.approx(18 / 6 - 9 / 6)
    assert res.p_value == float(_enumerated_p(TINY_A, TINY_B))


def test_monte_carlo_p_approaches_the_exact_p() -> None:
    exact = day_swap_test(*_table(TINY_A, TINY_B), n_perm=None).p_value
    mc = day_swap_test(*_table(TINY_A, TINY_B), n_perm=40_000, seed=1).p_value
    assert 0.0 < exact < 1.0
    assert abs(mc - exact) < 4 * np.sqrt(exact * (1 - exact) / 40_000)


Test = Callable[..., PermutationResult]


def _call(
    test: Test,
    values: NDArray[np.float64],
    arm: NDArray[np.int64],
    day: NDArray[np.int64],
    n_perm: int = 99,
    seed: int = 3,
) -> PermutationResult:
    if test is day_swap_test:
        return day_swap_test(values, arm, day, n_perm=n_perm, seed=seed)
    return entry_shuffle_test(values, arm, n_perm=n_perm, seed=seed)


@pytest.mark.parametrize("test", [day_swap_test, entry_shuffle_test])
def test_p_value_has_the_plus_one_floor_and_a_ceiling_of_one(test: Test) -> None:
    days = np.tile(np.arange(30), 2)
    arm = np.repeat([0, 1], 30)
    apart = arm * 10.0 + days * 0.01
    assert _call(test, apart, arm, days).p_value == 1 / 100
    assert _call(test, np.full(60, 0.3), arm, days).p_value == 1.0


@pytest.mark.parametrize("test", [day_swap_test, entry_shuffle_test])
def test_row_order_and_arm_labels_do_not_matter(test: Test) -> None:
    values, arm, day = _correlated_null(np.random.default_rng(4))
    base = _call(test, values, arm, day)
    order = np.random.default_rng(5).permutation(values.size)
    assert _call(test, values[order], arm[order], day[order]) == base
    swapped = _call(test, values, 1 - arm, day)
    assert swapped.p_value == base.p_value
    assert swapped.statistic == pytest.approx(-base.statistic)


def test_day_level_size_holds_where_the_entry_shuffle_over_rejects() -> None:
    rng = np.random.default_rng(11)
    reps, alpha = 400, 0.05
    day_hits = entry_hits = 0
    for i in range(reps):
        values, arm, day = _correlated_null(rng)
        day_hits += day_swap_test(values, arm, day, n_perm=199, seed=i).p_value <= alpha
        entry_hits += entry_shuffle_test(values, arm, n_perm=199, seed=i).p_value <= alpha
    assert abs(day_hits / reps - alpha) < 3 * np.sqrt(alpha * (1 - alpha) / reps)
    assert entry_hits / reps > 0.15


@pytest.mark.parametrize(
    "values, arm, day",
    [
        ([], [], []),
        ([1.0, 2.0], [0, 1], [0]),
        ([1.0, np.nan], [0, 1], [0, 0]),
        ([1.0, 2.0, 3.0], [0, 1, 2], [0, 0, 0]),  # third arm label
        ([1.0, 2.0], [1, 1], [0, 0]),
        ([1.0, 2.0], [0, 1], [0, 1]),  # no day with both arms
        ([[1.0, 2.0]], [[0, 1]], [[0, 0]]),
    ],
)
def test_day_swap_validation(values: list[float], arm: list[int], day: list[int]) -> None:
    with pytest.raises(ValueError):
        day_swap_test(values, arm, day)


def test_permutation_settings_validation() -> None:
    with pytest.raises(ValueError):
        day_swap_test([1.0, 2.0], [0, 1], [0, 0], n_perm=0)
    with pytest.raises(ValueError):
        entry_shuffle_test([1.0, 2.0], [0, 1], n_perm=0)
    with pytest.raises(ValueError):
        entry_shuffle_test([1.0, 2.0], [0, 0])
    with pytest.raises(ValueError):  # too many days to enumerate
        day_swap_test(np.arange(50.0), np.tile([0, 1], 25), np.repeat(np.arange(25), 2), None)


def test_holm_hand_example_steps_down_and_keeps_input_order() -> None:
    # Thresholds 0.0167, 0.025, 0.05: 0.04 would pass its own but 0.03 fails first.
    assert holm_bonferroni([0.04, 0.01, 0.03]).tolist() == [False, True, False]
    assert benjamini_hochberg([0.04, 0.01, 0.03], q=0.05).all()
    assert holm_bonferroni([0.03, 0.04]).tolist() == [False, False]
    assert holm_bonferroni([0.02, 0.02, 0.04]).tolist() == [False, False, False]
    assert holm_bonferroni([0.01, 0.01, 0.04]).tolist() == [True, True, True]
    assert holm_bonferroni([]).tolist() == []


def test_holm_is_monotone_and_sits_between_bonferroni_and_bh() -> None:
    rng = np.random.default_rng(2)
    gained_over_bonferroni = lost_to_bh = 0
    for _ in range(300):
        p = rng.uniform(0, 1, 12) ** 4
        holm = holm_bonferroni(p, 0.05)
        bonferroni = p <= 0.05 / p.size
        bh = benjamini_hochberg(p, 0.05)
        assert not (bonferroni & ~holm).any()
        assert not (holm & ~bh).any()
        lower = p.copy()
        lower[rng.integers(p.size)] *= 0.1
        assert not (holm & ~holm_bonferroni(lower, 0.05)).any()
        assert not (holm & ~holm_bonferroni(p, 0.10)).any()
        gained_over_bonferroni += int((holm & ~bonferroni).sum())
        lost_to_bh += int((bh & ~holm).sum())
    assert gained_over_bonferroni > 0 and lost_to_bh > 0


@pytest.mark.parametrize(
    "p, alpha", [([1.2], 0.05), ([-0.1], 0.05), ([np.nan], 0.05), ([0.1], 1.0)]
)
def test_holm_validation(p: list[float], alpha: float) -> None:
    with pytest.raises(ValueError):
        holm_bonferroni(p, alpha)


# Five days, each wholly in one arm, with unequal numbers of entries.
BETWEEN = {1: (1, [3, 1]), 2: (0, [2]), 5: (1, [7, 4, 1]), 6: (0, [1, 1, 5]), 9: (0, [0])}


def _between() -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    rows = [(v, a, d) for d, (a, vs) in BETWEEN.items() for v in vs]
    values, arm, day = zip(*rows, strict=True)
    return np.array(values, dtype=np.float64), np.array(arm), np.array(day)


def _enumerated_label_share() -> Fraction:
    """Share of all choices of the arm-1 days with a difference at least the observed one."""

    def diff(chosen: tuple[int, ...]) -> Fraction:
        one = [v for d, (_, vs) in BETWEEN.items() if d in chosen for v in vs]
        two = [v for d, (_, vs) in BETWEEN.items() if d not in chosen for v in vs]
        return Fraction(sum(one), len(one)) - Fraction(sum(two), len(two))

    observed = abs(diff(tuple(d for d, (a, _) in BETWEEN.items() if a == 1)))
    choices = list(combinations(BETWEEN, 2))
    return Fraction(sum(abs(diff(c)) >= observed for c in choices), len(choices))


def test_cluster_label_p_approaches_full_enumeration() -> None:
    exact = float(_enumerated_label_share())
    values, arm, day = _between()
    res = cluster_label_test(values / 10, arm, day, n_perm=40_000, seed=1)
    assert 0.0 < exact < 1.0
    assert abs(res.p_value - exact) < 4 * np.sqrt(exact * (1 - exact) / 40_000)
    assert res.statistic == pytest.approx((16 / 5 - 9 / 5) / 10)
    assert (res.n_days, res.n_perm) == (5, 40_000)


def test_cluster_label_floor_order_and_label_symmetry() -> None:
    days = np.repeat(np.arange(30), 2)
    arm = np.repeat([0, 1], 30)
    assert cluster_label_test(arm * 10.0 + days * 0.01, arm, days, n_perm=99).p_value == 1 / 100
    values, arm, day = _between()
    base = cluster_label_test(values, arm, day, n_perm=199, seed=2)
    order = np.random.default_rng(0).permutation(values.size)
    assert cluster_label_test(values[order], arm[order], day[order], 199, 2) == base
    swapped = cluster_label_test(values, 1 - arm, day, 199, 2)
    assert swapped.p_value == base.p_value
    assert swapped.statistic == pytest.approx(-base.statistic)


@pytest.mark.parametrize(
    "arm, day, n_perm",
    [
        ([0, 1, 0], [0, 0, 1], 99),  # one day in both arms
        ([1, 1, 1], [0, 1, 2], 99),  # one arm only
        ([0, 1, 0], [0], 99),
        ([0, 1, 0], [0, 1, 2], 0),
    ],
)
def test_cluster_label_validation(arm: list[int], day: list[int], n_perm: int) -> None:
    with pytest.raises(ValueError):
        cluster_label_test([1.0, 2.0, 3.0], arm, day, n_perm=n_perm)
