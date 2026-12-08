"""Synthetic binary-leg panel with planted truths, depth ladders and optional stale books.

Generative model (every default is an illustrative round number, not an estimate):

* ``m ~ N(0, market_sd^2)`` is the market's information logit; ``u ~ N(0, info_sd^2)`` is
  information the market lacks; the true probability is ``sigmoid(m + u)``.
* ``q_fair = E_u[sigmoid(m + u)]`` by 32-node Gauss-Hermite quadrature, so the market is
  calibrated given its own information.
* ``market_p = sigmoid(price_bias * logit(q_fair))``; ``price_bias < 1`` underprices favourites.
* ``model_p = sigmoid(overconfidence * (m + u + e))`` with ``e ~ N(0, model_noise_sd^2)``.
* ``fresh_ask = clip(round_tick(market_p + half_spread), tick, 1 - tick)``.
* A Bernoulli(``stale_fraction``) share of legs shows a stale book quoted from
  ``m_old = m - d``, ``d ~ N(0, stale_drift_sd^2)`` (same ``u`` integration, same bias), with
  ``book_age_min ~ U(180, 540)``; fresh legs have ``book_age_min ~ U(0, 4)``.
* ``outcome ~ Bernoulli(true_p)``.
* Ladder: level ``k`` is ``ask + k * level_step`` clipped to ``1 - tick``, each of ``level_size``.

RNG: ``SeedSequence(seed).spawn(2)``. Stream 0 draws ``m, u, e, outcome``; stream 1 draws the
stale flags, ages and drifts. Changing ``stale_fraction`` leaves every stream-0 column identical.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
from numpy.typing import NDArray
from scipy.special import expit, logit

from weather_pm_quant.schemas import BookLevel

Floats = NDArray[np.float64]

_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(32)
_GH_W = _GH_W / _GH_W.sum()


@dataclass(frozen=True)
class LegPanelConfig:
    """Panel parameters (all defaults illustrative)."""

    n_days: int = 400
    cells_per_day: int = 6
    start_date: date = date(2024, 1, 1)
    seed: int = 0
    market_sd: float = 1.0
    info_sd: float = 0.0
    model_noise_sd: float = 0.4
    overconfidence: float = 1.0
    price_bias: float = 1.0
    half_spread: float = 0.02
    tick: float = 0.01
    fee_rate: float = 0.02
    n_levels: int = 6
    level_step: float = 0.04
    level_size: float = 50.0
    stale_fraction: float = 0.0
    stale_drift_sd: float = 0.8
    settle_lag_days: int = 1


@dataclass(frozen=True)
class LegPanel:
    """Arrays aligned by leg; ``n = n_days * cells_per_day``."""

    config: LegPanelConfig
    date: NDArray[np.int64]
    cell: NDArray[np.str_]
    true_p: Floats
    market_p: Floats
    model_p: Floats
    ask: Floats
    fresh_ask: Floats
    ladder_price: NDArray[np.float64]
    ladder_size: NDArray[np.float64]
    book_age_min: Floats
    outcome: NDArray[np.int8]
    settle_date: NDArray[np.int64]

    def levels(self, i: int) -> tuple[BookLevel, ...]:
        """The ask ladder of leg ``i``."""
        return tuple(
            BookLevel(float(p), float(s))
            for p, s in zip(self.ladder_price[i], self.ladder_size[i], strict=True)
        )

    def fee(self) -> Floats:
        """Per-contract fee at the seen ask: ``fee_rate * ask``."""
        return np.asarray(self.config.fee_rate * self.ask, dtype=np.float64)


def fair_probability(m: Floats | float, info_sd: float) -> Floats:
    """``E[sigmoid(m + u)]`` for ``u ~ N(0, info_sd^2)`` (32-node Gauss-Hermite)."""
    m_arr = np.asarray(m, dtype=np.float64)
    if info_sd == 0.0:
        return np.asarray(expit(m_arr), dtype=np.float64)
    nodes = m_arr[..., None] + info_sd * _GH_X
    return np.asarray(expit(nodes) @ _GH_W, dtype=np.float64)


def _market_prob(m: Floats, info_sd: float, price_bias: float) -> Floats:
    q = np.clip(fair_probability(m, info_sd), 1e-12, 1.0 - 1e-12)
    return np.asarray(expit(price_bias * logit(q)), dtype=np.float64)


def _quote(p: Floats, cfg: LegPanelConfig) -> Floats:
    ticked = np.round((p + cfg.half_spread) / cfg.tick) * cfg.tick
    return np.round(np.clip(ticked, cfg.tick, 1.0 - cfg.tick), 10)


def generate_legs(cfg: LegPanelConfig) -> LegPanel:
    """Generate the leg panel (vectorised)."""
    n = cfg.n_days * cfg.cells_per_day
    ss0, ss1 = np.random.SeedSequence(cfg.seed).spawn(2)
    r0 = np.random.default_rng(ss0)
    r1 = np.random.default_rng(ss1)

    m = r0.normal(0.0, cfg.market_sd, n)
    u = r0.normal(0.0, 1.0, n) * cfg.info_sd
    e = r0.normal(0.0, cfg.model_noise_sd, n)
    draw = r0.uniform(size=n)

    stale_u = r1.uniform(size=n)
    age_stale = r1.uniform(180.0, 540.0, n)
    age_fresh = r1.uniform(0.0, 4.0, n)
    drift = r1.normal(0.0, cfg.stale_drift_sd, n)

    true_p = np.asarray(expit(m + u), dtype=np.float64)
    market_p = _market_prob(m, cfg.info_sd, cfg.price_bias)
    model_p = np.asarray(expit(cfg.overconfidence * (m + u + e)), dtype=np.float64)
    outcome = (draw < true_p).astype(np.int8)

    fresh_ask = _quote(market_p, cfg)
    stale = stale_u < cfg.stale_fraction
    old_p = _market_prob(m - drift, cfg.info_sd, cfg.price_bias)
    ask = np.where(stale, _quote(old_p, cfg), fresh_ask)
    age = np.where(stale, age_stale, age_fresh)

    steps = np.arange(cfg.n_levels) * cfg.level_step
    ladder_price = np.minimum(ask[:, None] + steps[None, :], 1.0 - cfg.tick)
    ladder_size = np.full((n, cfg.n_levels), cfg.level_size, dtype=np.float64)

    day = np.repeat(np.arange(cfg.n_days, dtype=np.int64), cfg.cells_per_day)
    ordinal = cfg.start_date.toordinal() + day
    cell = np.array([f"cell_{k:03d}" for k in range(cfg.cells_per_day)] * cfg.n_days)

    return LegPanel(
        config=cfg,
        date=ordinal.astype(np.int64),
        cell=cell,
        true_p=true_p,
        market_p=market_p,
        model_p=model_p,
        ask=np.asarray(ask, dtype=np.float64),
        fresh_ask=fresh_ask,
        ladder_price=ladder_price,
        ladder_size=ladder_size,
        book_age_min=np.asarray(age, dtype=np.float64),
        outcome=outcome,
        settle_date=(ordinal + cfg.settle_lag_days).astype(np.int64),
    )
