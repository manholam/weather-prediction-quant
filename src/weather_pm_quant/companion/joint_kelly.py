"""Demo: size several correlated strikes on one integer outcome together.

One synthetic integer outcome with a planted distribution, and one "at or above" contract per
strike. Four questions: what joint sizing changes against sizing each strike alone, what a held
position does to the added stake, how growth and drawdown depend on the Kelly fraction when the
probabilities are noisy estimates, and what happens without an edge. All numbers are illustrative.

At the same nominal fraction the two sizing rules spend very different amounts, so that comparison
mixes allocation with stake size. An equal-spend comparison, with the independent full-Kelly stakes
rescaled to the joint spend, was added after the same-fraction results were seen, to separate the
two.

Each simulated path keeps one noisy estimate throughout: estimation error does not average out
over its rounds.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from weather_pm_quant.backtest.joint_kelly import joint_kelly
from weather_pm_quant.backtest.kelly import kelly_fraction
from weather_pm_quant.evaluation import wilson_interval

if TYPE_CHECKING:
    from weather_pm_quant.companion.registry import CompanionSettings

# Illustrative round numbers.
TRUE_P = (0.02, 0.05, 0.10, 0.18, 0.25, 0.20, 0.12, 0.06, 0.02)  # outcomes 0, 1, ..., 8
STRIKES = (3, 4, 5, 6)  # each contract pays if the outcome is at or above its strike
ASKS = (0.77, 0.58, 0.34, 0.16)
FEE_RATE = 0.02
BANKROLL = 1000.0
HEADLINE_FRACTION = 0.1
FRACTIONS = (0.1, 0.25, 0.5, 1.0)
HELD_UNITS = 200.0
LONG_STRIKE = 5  # held "at or above" position
HEDGE_BELOW = 4  # held "below" position
NOISE_SD = 0.25  # of the log of each outcome probability, before renormalising
ROUNDS = 250  # bets per simulated path
DEEP_DRAWDOWN = 0.5
SPREAD_LEVEL = 0.90  # central share of replicates shown for simulated quantities
SHARE_CI_LEVEL = 0.95


def _payoff() -> NDArray[np.float64]:
    outcomes = np.arange(len(TRUE_P))
    return np.stack([(outcomes >= k).astype(np.float64) for k in STRIKES])


def _multipliers(contracts: NDArray[np.float64], costs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Wealth after one round over wealth before, by outcome, for stakes set on ``BANKROLL``."""
    out: NDArray[np.float64] = 1.0 + contracts @ (_payoff() - costs[:, None]) / BANKROLL
    return out


def _growth(p: NDArray[np.float64], mult: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact expected log growth per round; ``-inf`` if a possible outcome loses everything."""
    with np.errstate(divide="ignore"):
        out: NDArray[np.float64] = np.log(np.maximum(mult, 0.0)) @ p
    return out


def _sizing(p: NDArray[np.float64], costs: NDArray[np.float64]) -> dict[str, Any]:
    """Joint Kelly against one ``kelly_fraction`` per strike, scored under the planted truth.

    As in the replay, independent stakes are scaled down together if they exceed the bankroll.
    """
    pay = _payoff()
    wins = pay @ p

    def independent(f: float) -> NDArray[np.float64]:
        stake = np.array(
            [kelly_fraction(float(w), float(c), f) for w, c in zip(wins, costs, strict=True)]
        )
        out: NDArray[np.float64] = stake / max(1.0, float(stake.sum())) * BANKROLL / costs
        return out

    def score(rows: list[NDArray[np.float64]]) -> dict[str, Any]:
        mults = [_multipliers(x, costs) for x in rows]
        return {
            "contracts": rows,
            "spend": [float(costs @ x) for x in rows],
            "worst_loss": [float(BANKROLL * (1.0 - m.min())) for m in mults],
            "expected_log_growth": [float(_growth(p, m)) for m in mults],
        }

    joint = [joint_kelly(p, pay, costs, BANKROLL, fraction=f).contracts for f in FRACTIONS]
    full = independent(1.0)
    joint_full = joint_kelly(p, pay, costs, BANKROLL, fraction=1.0).contracts
    same = [independent(f) for f in FRACTIONS]
    return {
        "joint": score(joint),
        "independent": score(same),
        "independent_equal_spend": score(
            [full * float(costs @ x) / float(costs @ full) for x in joint]
        ),
        "independent_effective_fraction": [
            float(costs @ x) / float(costs @ joint_full) for x in same
        ],
    }


def _holding(p: NDArray[np.float64], costs: NDArray[np.float64]) -> dict[str, Any]:
    """Added stake at the headline fraction without a holding, with a long one and with a hedge."""
    outcomes = np.arange(len(TRUE_P))
    books = {
        "base": np.zeros(len(TRUE_P)),
        "long": HELD_UNITS * (outcomes >= LONG_STRIKE),
        "hedge": HELD_UNITS * (outcomes < HEDGE_BELOW),
    }
    out: dict[str, Any] = {
        "held_units": HELD_UNITS,
        "long_strike": LONG_STRIKE,
        "hedge_below": HEDGE_BELOW,
    }
    for name, held in books.items():
        res = joint_kelly(p, _payoff(), costs, BANKROLL, held=held, fraction=HEADLINE_FRACTION)
        key = "base" if name == "base" else f"{name}_added"
        out[f"{key}_contracts"] = res.contracts
        out[f"{key}_spend"] = float(costs @ res.contracts)
    return out


def _spread(x: NDArray[np.float64]) -> list[float]:
    """Median and the central ``SPREAD_LEVEL`` range of one value per replicate."""
    tail = (1.0 - SPREAD_LEVEL) / 2.0
    return [float(v) for v in np.quantile(x, [0.5, tail, 1.0 - tail], method="nearest")]


def _paths(
    p: NDArray[np.float64], full: NDArray[np.float64], outcomes: NDArray[np.int64]
) -> dict[str, list[Any]]:
    """Growth and drawdown by fraction for ``full``, the full-Kelly multipliers per replicate."""
    reps = len(outcomes)
    out: dict[str, list[Any]] = {
        "expected_log_growth_mean": [],
        "share_negative_expected_growth": [],
        "path_growth": [],
        "max_drawdown": [],
        "share_deep_drawdown": [],
        "share_deep_drawdown_ci": [],
    }
    for f in FRACTIONS:
        mult = 1.0 + f * (full - 1.0)  # the added stake, hence the gain, is linear in f
        expected = _growth(p, mult)
        log_wealth = np.cumsum(np.log(np.take_along_axis(mult, outcomes, axis=1)), axis=1)
        peak = np.maximum.accumulate(np.maximum(log_wealth, 0.0), axis=1)
        drawdown = (1.0 - np.exp(log_wealth - peak)).max(axis=1)
        deep = int((drawdown > DEEP_DRAWDOWN).sum())
        out["expected_log_growth_mean"].append(float(expected.mean()))
        out["share_negative_expected_growth"].append(float((expected < 0.0).mean()))
        out["path_growth"].append(_spread(log_wealth[:, -1] / ROUNDS))
        out["max_drawdown"].append(_spread(drawdown))
        out["share_deep_drawdown"].append(deep / reps)
        out["share_deep_drawdown_ci"].append(wilson_interval(deep, reps))
    return out


def run(s: CompanionSettings) -> dict[str, Any]:
    """All four comparisons; ``s.n_boot`` is the number of noisy estimates and paths."""
    p = np.array(TRUE_P)
    pay = _payoff()
    costs = np.array(ASKS) * (1.0 + FEE_RATE)
    fair = pay @ p  # the no-edge market asks the true probability, so the fee removes any edge
    fair_costs = fair * (1.0 + FEE_RATE)
    rng = np.random.default_rng(s.seed)
    reps = s.n_boot
    estimates = p * np.exp(NOISE_SD * rng.standard_normal((reps, p.size)))
    estimates /= estimates.sum(axis=1, keepdims=True)
    outcomes = rng.choice(p.size, size=(reps, ROUNDS), p=p)

    def full_kelly(q: NDArray[np.float64], c: NDArray[np.float64]) -> NDArray[np.float64]:
        return joint_kelly(q, pay, c, BANKROLL, fraction=1.0).contracts

    noisy = np.stack([_multipliers(full_kelly(q, costs), costs) for q in estimates])
    known = np.tile(_multipliers(full_kelly(p, costs), costs), (reps, 1))
    fair_stakes = [full_kelly(q, fair_costs) for q in estimates]
    fair_noisy = np.stack([_multipliers(x, fair_costs) for x in fair_stakes])
    return {
        "outcome_probs": p,
        "strikes": list(STRIKES),
        "win_probs": fair,
        "asks": list(ASKS),
        "costs": costs,
        "fee_rate": FEE_RATE,
        "bankroll": BANKROLL,
        "headline_fraction": HEADLINE_FRACTION,
        "fractions": list(FRACTIONS),
        "noise_sd": NOISE_SD,
        "n_reps": reps,
        "rounds": ROUNDS,
        "deep_drawdown": DEEP_DRAWDOWN,
        "spread_level": SPREAD_LEVEL,
        "share_ci_level": SHARE_CI_LEVEL,
        "sizing": _sizing(p, costs),
        "holding": _holding(p, costs),
        "noisy": _paths(p, noisy, outcomes),
        "known_truth": _paths(p, known, outcomes),
        "no_edge": {
            "contracts": full_kelly(p, fair_costs),
            "noisy_share_staking": float(np.mean([x.sum() > 0.0 for x in fair_stakes])),
            "noisy": _paths(p, fair_noisy, outcomes),
        },
    }


def plot(res: dict[str, Any], path: Path) -> None:
    """Stakes and growth by sizing rule, then growth and drawdown under noisy estimates."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    (stakes, growth), (sim, drawdown) = axes
    sizing = res["sizing"]
    fractions = res["fractions"]
    head = fractions.index(res["headline_fraction"])
    x = np.arange(len(res["strikes"]))
    for name, colour, shift in (("joint", "C0", -0.2), ("independent", "C1", 0.2)):
        cost = np.asarray(res["costs"]) * np.asarray(sizing[name]["contracts"][head])
        stakes.bar(x + shift, cost, width=0.38, color=colour, label=name)
        growth.plot(
            fractions,
            sizing[name]["expected_log_growth"],
            marker="o",
            color=colour,
            label=name,
        )
    growth.plot(
        fractions,
        sizing["independent_equal_spend"]["expected_log_growth"],
        marker="s",
        linestyle="--",
        color="C1",
        label="independent, joint's spend",
    )
    stakes.set_xticks(x, [f">= {k}" for k in res["strikes"]])
    stakes.set_ylabel("dollars staked")
    stakes.set_title(f"Stake by strike at fraction {res['headline_fraction']:g}", fontsize=10)
    growth.set_ylabel("expected log growth per round")
    growth.set_title("Known probabilities", fontsize=10)

    f = np.asarray(fractions)
    for ax, key, title in (
        (sim, "path_growth", "Simulated log growth per round"),
        (drawdown, "max_drawdown", "Simulated maximum drawdown"),
    ):
        for name, label, colour, shift in (
            ("known_truth", "true probabilities", "C2", -0.008),
            ("noisy", "noisy estimates", "C3", 0.008),
        ):
            mid, low, high = np.asarray(res[name][key], dtype=np.float64).T
            ax.errorbar(
                f + shift,
                mid,
                yerr=[mid - low, high - mid],
                marker="o",
                capsize=3,
                color=colour,
                label=label,
            )
        ax.set_title(
            f"{title}\nmedian, central {res['spread_level']:.0%} of {res['n_reps']} paths",
            fontsize=10,
        )
    for ax in (growth, sim, drawdown):
        ax.set_xlabel("Kelly fraction")
        ax.set_xticks(fractions)
    for ax in axes.flat:
        ax.legend(fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
