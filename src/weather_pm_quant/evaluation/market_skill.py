"""Brier skill against a market probability and walk-forward log-odds recalibration.

``p`` is a model probability, ``q_hat`` the market's probability of the same binary event and
``y`` its 0/1 outcome. Positive gains and skill mean ``p`` has the lower squared error.
All defaults are illustrative round numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.special import expit, logit

Floats = NDArray[np.float64]

CLIP = 1e-6


def logit_clipped(p: ArrayLike) -> Floats:
    """``logit(p)`` with ``p`` first clipped to ``[1e-6, 1 - 1e-6]``."""
    pa = np.clip(np.asarray(p, dtype=np.float64), CLIP, 1.0 - CLIP)
    return np.asarray(logit(pa), dtype=np.float64)


def brier_gain(p: ArrayLike, q_hat: ArrayLike, y: ArrayLike) -> Floats:
    """Per-leg ``(q_hat - y)^2 - (p - y)^2``."""
    pa, qa, ya = (np.asarray(v, dtype=np.float64) for v in (p, q_hat, y))
    return np.asarray((qa - ya) ** 2 - (pa - ya) ** 2, dtype=np.float64)


def bss_vs_market(p: ArrayLike, q_hat: ArrayLike, y: ArrayLike) -> float:
    """Brier skill score with the market as reference: ``1 - sum(p-y)^2 / sum(q_hat-y)^2``."""
    pa, qa, ya = (np.asarray(v, dtype=np.float64) for v in (p, q_hat, y))
    return float(1.0 - np.sum((pa - ya) ** 2) / np.sum((qa - ya) ** 2))


def _fit(design: Floats, y: Floats, start: Floats) -> Floats:
    """Logistic maximum likelihood on a design matrix that already holds the intercept."""

    def objective(beta: Floats) -> tuple[float, Floats]:
        eta = np.asarray(design @ beta, dtype=np.float64)
        loss = float(np.mean(np.logaddexp(0.0, eta) - y * eta))
        grad = np.asarray(design.T @ (expit(eta) - y) / y.size, dtype=np.float64)
        return loss, grad

    res = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"gtol": 1e-9, "ftol": 1e-15, "maxiter": 500},
    )
    if not np.abs(np.asarray(res.jac, dtype=np.float64)).max() < 1e-5:
        raise RuntimeError(f"logistic fit did not converge: {res.message}")
    return np.asarray(res.x, dtype=np.float64)


def _design(x: Floats) -> Floats:
    xa = np.asarray(x, dtype=np.float64)
    if xa.ndim == 1:
        xa = xa[:, None]
    return np.column_stack([np.ones(xa.shape[0]), xa])


def fit_logistic(x: NDArray[np.float64], y: ArrayLike) -> Floats:
    """Maximum-likelihood coefficients ``(intercept, b_1, ..., b_k)`` of ``logit P(y=1)``.

    ``x`` has shape ``(n,)`` or ``(n, k)`` and no intercept column. Fitted with scipy L-BFGS-B
    using the analytic gradient, without a penalty.
    """
    design = _design(x)
    return _fit(design, np.asarray(y, dtype=np.float64), np.zeros(design.shape[1]))


def reliability_slope(p: ArrayLike, y: ArrayLike) -> tuple[float, float]:
    """``(a, b)`` of ``logit P(y=1) = a + b logit p``; calibrated forecasts have ``a=0, b=1``."""
    a, b = fit_logistic(logit_clipped(p), y)
    return float(a), float(b)


@dataclass(frozen=True)
class FitWindow:
    """One successful refit: its date, training size, latest training settlement and fit."""

    refit_date: int
    n_train: int
    max_train_settle: int
    coef: tuple[float, ...]


@dataclass(frozen=True)
class WalkForward:
    """Out-of-sample probabilities (``nan`` where ``scored`` is False) and the fits used."""

    p_recal: Floats
    scored: NDArray[np.bool_]
    windows: tuple[FitWindow, ...]


def walk_forward_recalibration(
    date: ArrayLike,
    settle_date: ArrayLike,
    y: ArrayLike,
    features: NDArray[np.float64],
    purge_days: int = 4,
    refit_every_days: int = 30,
    min_train: int = 200,
) -> WalkForward:
    """Expanding-window logistic recalibration with a purge on the settlement date.

    Refit dates are the grid ``first_date + j * refit_every_days``. At refit date ``r`` the
    training rows are those with ``settle_date <= r - purge_days`` (an outcome is usable only once
    settled, whatever the leg's own date), and the fit applies to legs dated from the refit date up
    to the next one (``r <= date < r + refit_every_days``). A grid date with fewer than
    ``min_train`` training rows fits nothing: its rows keep the previous fit, or are not scored if
    there is none. Dates are integer day numbers; ``features`` (shape ``(n, k)``, no intercept) are
    used as given.
    """
    d = np.asarray(date, dtype=np.int64)
    settle = np.asarray(settle_date, dtype=np.int64)
    ya = np.asarray(y, dtype=np.float64)
    design = _design(features)
    if not d.shape == settle.shape == ya.shape == (design.shape[0],) or d.size == 0:
        raise ValueError("date, settle_date, y and features must align and be non-empty")
    if refit_every_days < 1 or purge_days < 0 or min_train < 1:
        raise ValueError("need refit_every_days >= 1, purge_days >= 0 and min_train >= 1")

    p_recal = np.full(d.size, np.nan)
    scored = np.zeros(d.size, dtype=np.bool_)
    windows: list[FitWindow] = []
    coef: Floats | None = None
    for r in range(int(d.min()), int(d.max()) + 1, refit_every_days):
        train = settle <= r - purge_days
        n_train = int(train.sum())
        if n_train >= min_train:
            coef = _fit(design[train], ya[train], np.zeros(design.shape[1]))
            windows.append(
                FitWindow(r, n_train, int(settle[train].max()), tuple(float(c) for c in coef))
            )
        if coef is None:
            continue
        rows = (d >= r) & (d < r + refit_every_days)
        p_recal[rows] = expit(design[rows] @ coef)
        scored[rows] = True
    return WalkForward(p_recal, scored, tuple(windows))
