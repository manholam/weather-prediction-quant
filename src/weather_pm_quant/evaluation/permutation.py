"""Two-arm permutation tests on per-entry values that carry a day label."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

Floats = NDArray[np.float64]

MAX_EXACT_DAYS = 16  # 2**16 swap patterns is the largest full enumeration offered


@dataclass(frozen=True)
class PermutationResult:
    """Result of a two-arm permutation test.

    statistic:  mean of arm 1 minus mean of arm 0, over the entries the test used.
    p_value:    two-sided, ``(1 + #{|T*| >= |T|}) / (1 + n_perm)``.
    n_perm:     number of rearrangements compared with the observed one.
    n_days:     days used (0 for the entry shuffle, which ignores days).
    n_days_dropped: days left out because only one arm traded.
    """

    statistic: float
    p_value: float
    n_perm: int
    n_days: int
    n_days_dropped: int


def _checked(values: ArrayLike, arm: ArrayLike) -> tuple[Floats, NDArray[np.bool_]]:
    v = np.asarray(values, dtype=np.float64)
    a = np.asarray(arm)
    if v.ndim != 1 or a.shape != v.shape or v.size == 0 or not np.isfinite(v).all():
        raise ValueError("values must be a finite, non-empty 1-D array and arm must match it")
    if not np.isin(a, (0, 1)).all():
        raise ValueError("arm must hold only 0 and 1")
    return v, np.asarray(a == 1, dtype=np.bool_)


def _p_value(t_star: Floats, observed: float, values: Floats) -> float:
    # A rearrangement that ties with the observed one can differ from it by rounding.
    tol = 1e-12 * float(np.abs(values).max())
    hits = int((np.abs(t_star) >= abs(observed) - tol).sum())
    return (1 + hits) / (1 + t_star.size)


def day_swap_test(
    values: ArrayLike,
    arm: ArrayLike,
    day: ArrayLike,
    n_perm: int | None = 999,
    seed: int = 0,
) -> PermutationResult:
    """Permutation test of two arms that swaps the arm labels of whole days.

    ``values[i]`` belongs to arm ``arm[i]`` (0 or 1) on day ``day[i]``. The statistic is the
    difference of the two entry means, ``mean(arm 1) - mean(arm 0)``. Each rearrangement picks a
    set of days and, on those days, gives all arm-1 entries to arm 0 and the reverse. Days may
    hold any number of entries in each arm; the counts move with the entries.

    Exchangeability assumption: under the null, swapping the two arms' blocks of entries on any
    set of days leaves the joint distribution of the data unchanged. This is more than equal
    means: entry counts and spread must be alike in the two arms, and days must not carry a
    persistent effect of one arm that runs across days (independent days are enough). Entries
    that share a day may be correlated in any way.

    Days on which only one arm trades are dropped, and counted in ``n_days_dropped``. Swapping
    such a day would also assume that which arm trades is itself random. Dropping them assumes
    that whether an arm trades does not depend on the outcomes; if it does, the comparison on
    the common days answers a narrower question.

    ``n_perm`` swap patterns are drawn with equal chances (``seed`` fixes them). ``n_perm=None``
    enumerates every pattern, for at most ``MAX_EXACT_DAYS`` days: the observed arrangement is
    then the "+1" and the p-value is exact.
    """
    v, one = _checked(values, arm)
    d = np.asarray(day)
    if d.shape != v.shape:
        raise ValueError("day must match values")
    if n_perm is not None and n_perm < 1:
        raise ValueError("n_perm must be >= 1 or None")

    # A fixed row order makes the floating-point day sums independent of the input order.
    order = np.lexsort((v, one, d))
    v, one, d = v[order], one[order], d[order]
    days, index = np.unique(d, return_inverse=True)
    g = days.size
    n1 = np.bincount(index[one], minlength=g)
    n0 = np.bincount(index[~one], minlength=g)
    common = (n1 > 0) & (n0 > 0)
    if not common.any():
        raise ValueError("need at least one day on which both arms trade")
    s1 = np.bincount(index[one], weights=v[one], minlength=g)[common]
    s0 = np.bincount(index[~one], weights=v[~one], minlength=g)[common]
    n1, n0 = n1[common], n0[common]
    used = int(common.sum())

    if n_perm is None:
        if used > MAX_EXACT_DAYS:
            raise ValueError(f"exact enumeration needs at most {MAX_EXACT_DAYS} days")
        codes = np.arange(1, 2**used)  # pattern 0 is the observed arrangement
        swaps = ((codes[:, None] >> np.arange(used)) & 1).astype(np.float64)
    else:
        rng = np.random.default_rng(seed)
        swaps = rng.integers(0, 2, size=(n_perm, used)).astype(np.float64)

    moved = swaps @ (n0 - n1).astype(np.float64)
    t_star = (s1.sum() + swaps @ (s0 - s1)) / (n1.sum() + moved) - (
        s0.sum() + swaps @ (s1 - s0)
    ) / (n0.sum() - moved)
    observed = float(s1.sum() / n1.sum() - s0.sum() / n0.sum())
    return PermutationResult(
        statistic=observed,
        p_value=_p_value(t_star, observed, v),
        n_perm=int(t_star.size),
        n_days=used,
        n_days_dropped=g - used,
    )


def entry_shuffle_test(
    values: ArrayLike, arm: ArrayLike, n_perm: int = 999, seed: int = 0
) -> PermutationResult:
    """The naive test: shuffle arm labels among single entries, keeping each arm's size.

    This is the WRONG unit when entries share a day. It treats every entry as exchangeable with
    every other, so correlated entries count as independent evidence and the test rejects a true
    null far more often than its nominal level. It is here to show that failure; use
    :func:`day_swap_test` for data with a day label.
    """
    v, one = _checked(values, arm)
    n, k1 = v.size, int(one.sum())
    if n_perm < 1 or not 0 < k1 < n:
        raise ValueError("need n_perm >= 1 and at least one entry in each arm")
    # Draw which sorted values form the smaller arm. The draw does not look at the labels, so
    # the p-value does not depend on row order or on which arm is called 1.
    k = min(k1, n - k1)
    order = np.argsort(v, kind="stable")
    ordered, one = v[order], one[order]
    base = np.zeros((n_perm, n), dtype=np.int8)
    base[:, :k] = 1
    picked = np.random.default_rng(seed).permuted(base, axis=1) @ ordered
    t_star = picked / k - (ordered.sum() - picked) / (n - k)
    observed = float(ordered[one].mean() - ordered[~one].mean())
    return PermutationResult(
        statistic=observed,
        p_value=_p_value(t_star, observed, v),
        n_perm=n_perm,
        n_days=0,
        n_days_dropped=0,
    )


def cluster_label_test(
    values: ArrayLike,
    arm: ArrayLike,
    cluster: ArrayLike,
    n_perm: int = 999,
    seed: int = 0,
) -> PermutationResult:
    """Permutation test of two arms made of different clusters (days, weeks).

    Every cluster belongs wholly to one arm; for two arms observed on the same days use
    :func:`day_swap_test`. The statistic is the difference of the two entry means. Each
    rearrangement draws again which clusters form arm 1, keeping the number of clusters in each
    arm, so entries of a cluster stay together.

    Exchangeability assumption: under the null every such choice of clusters is equally likely,
    as when arms are assigned to clusters at random. Entries within a cluster may be correlated
    in any way; clusters that depend on their neighbours are fine only if the assignment to
    arms was random. ``n_days`` of the result counts clusters.
    """
    v, one = _checked(values, arm)
    c = np.asarray(cluster)
    if c.shape != v.shape or n_perm < 1:
        raise ValueError("cluster must match values and n_perm must be >= 1")
    order = np.lexsort((v, c))
    v, one, c = v[order], one[order], c[order]
    names, index = np.unique(c, return_inverse=True)
    g = names.size
    n = np.bincount(index, minlength=g)
    n_one = np.bincount(index[one], minlength=g)
    if ((n_one > 0) & (n_one < n)).any():
        raise ValueError("every cluster must lie wholly in one arm")
    in_one = n_one > 0
    k1 = int(in_one.sum())
    if not 0 < k1 < g:
        raise ValueError("need at least one cluster in each arm")
    s = np.bincount(index, weights=v, minlength=g)

    # Draw the clusters of the smaller arm without looking at the labels (see the entry shuffle).
    base = np.zeros((n_perm, g), dtype=np.int8)
    base[:, : min(k1, g - k1)] = 1
    picked = np.random.default_rng(seed).permuted(base, axis=1).astype(np.float64)
    part_sum, part_n = picked @ s, picked @ n.astype(np.float64)
    t_star = part_sum / part_n - (s.sum() - part_sum) / (n.sum() - part_n)
    observed = float(s[in_one].sum() / n[in_one].sum() - s[~in_one].sum() / n[~in_one].sum())
    return PermutationResult(
        statistic=observed,
        p_value=_p_value(t_star, observed, v),
        n_perm=n_perm,
        n_days=g,
        n_days_dropped=0,
    )
