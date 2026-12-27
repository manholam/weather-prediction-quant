"""Public forecast distributions against Polymarket prices on the committed slice.

The unit of the comparison is one event (city and target date) with 11 exclusive buckets. Each
event is scored by the Brier score summed over its buckets, averaged over the three cities per
date, on the dates where all three have a complete book. One test decides: Diebold-Mariano on
the per-date difference, EMOS minus market, with Newey-West variance and the small-sample
correction. The date bootstrap beside it is secondary, as is the log score. Everything else here
is descriptive.

The forecasts are a frame with columns :data:`FORECAST_COLUMNS`: ``model`` is ``"emos"`` or
``"climatology"``, ``mean_c`` and ``sd_c`` describe a Gaussian for the day's maximum in degrees
Celsius, and ``known_at_utc`` may not be later than the event's decision. The entry point takes
no forecast: it builds the frame itself (``studies.public_forecast``).

The entry point runs only once ``docs/ANALYSIS_PLAN.md`` is committed and unchanged, and writes
into its output the hash of the commit that last changed it, the SHA-256 of the forecast frame
and the SHA-256 of every input file.

``python -m weather_pm_quant.studies.market_comparison``
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from weather_pm_quant.backtest.joint_kelly import joint_kelly
from weather_pm_quant.backtest.kelly import kelly_fraction
from weather_pm_quant.backtest.ladder import LadderBuy, buy_contracts, buy_stake, taker_fee
from weather_pm_quant.evaluation import (
    brier_score_categorical,
    date_cluster_bootstrap,
    diebold_mariano,
    log_score_categorical,
    mean_by_complete_date,
    minimum_detectable_difference,
)
from weather_pm_quant.forecast.skill import hac_interval, newey_west_lags
from weather_pm_quant.ingest.market_slice import (
    BUCKET_KEYS,
    EVENT_KEYS,
    N_BUCKETS,
    SLICE_DIR,
    MarketSlice,
    decision_time,
    load_market_slice,
)
from weather_pm_quant.ingest.sample import sha256_file
from weather_pm_quant.markets import (
    market_probs,
    mids,
    overround,
    settlement_bucket_probs,
    to_settlement_unit,
)
from weather_pm_quant.schemas import BookLevel
from weather_pm_quant.studies.public_forecast import (
    FORECAST_COLUMNS,
    INPUT_FILES,
    MODELS,
    frame_sha256,
    public_forecast,
)

SLICE_FILES = ("events.parquet", "decision_books.parquet", "hourly_top.parquet")
LOG_FLOOR = 0.001  # the smallest price step of the venue
CONTRACTS = 5.0  # the venue's minimum order
KELLY_FRACTION = 0.1
STAKES = (10.0, 50.0, 100.0, 500.0, 1000.0)  # dollars
MAX_STALE_HOURS = 12
N_BOOT = 2000
SEED = 20261227
ASSUMED_POWER = 0.8  # for the minimum detectable difference
REPO_ROOT = Path(__file__).resolve().parents[3]
PLAN_PATH = "docs/ANALYSIS_PLAN.md"

Floats = NDArray[np.float64]


def _event_forecasts(data: MarketSlice, forecasts: pd.DataFrame) -> pd.DataFrame:
    """One row per complete event and model, checked for presence and causality."""
    missing = set(FORECAST_COLUMNS) - set(forecasts.columns)
    if missing:
        raise ValueError(f"forecast columns missing: {sorted(missing)}")
    frame = forecasts.loc[forecasts["model"].isin(MODELS), list(FORECAST_COLUMNS)]
    if frame.duplicated(["city", "target_date", "model"]).any():
        raise ValueError("duplicate forecast rows")
    events = data.events.loc[data.events["complete_book"], EVENT_KEYS].drop_duplicates()
    wanted = events.merge(pd.DataFrame({"model": list(MODELS)}), how="cross")
    out = wanted.merge(frame, on=[*EVENT_KEYS, "model"], how="left")
    if out[["mean_c", "sd_c", "known_at_utc"]].isna().any().any():
        raise ValueError("a forecast is missing for a complete event")
    for city, day, known in zip(out["city"], out["target_date"], out["known_at_utc"], strict=True):
        if known > decision_time(city, day):
            raise ValueError(f"forecast for {city} {day} is after its decision")
    return out


def _complete_dates(events: pd.DataFrame) -> list[Any]:
    """Dates on which every city of the slice has a complete book."""
    n_cities = events["city"].nunique()
    held = events.loc[events["complete_book"]].groupby("target_date")["city"].nunique()
    return sorted(held[held == n_cities].index)


def _ladders(books: pd.DataFrame) -> dict[tuple[Any, ...], tuple[BookLevel, ...]]:
    """Ask ladder of every bucket, best price first."""
    asks = books.dropna(subset=["ask_price"]).sort_values([*BUCKET_KEYS, "level"])
    out: dict[tuple[Any, ...], list[BookLevel]] = {}
    rows = zip(
        asks[BUCKET_KEYS].itertuples(index=False, name=None),
        asks["ask_price"].to_numpy(dtype=float),
        asks["ask_size"].to_numpy(dtype=float),
        strict=True,
    )
    for key, price, size in rows:
        out.setdefault(key, []).append(BookLevel(float(price), float(size)))
    return {key: tuple(levels) for key, levels in out.items()}


def bucket_table(data: MarketSlice, forecasts: pd.DataFrame) -> pd.DataFrame:
    """One row per bucket of every event on a complete date, with all three probabilities."""
    checked = _event_forecasts(data, forecasts)
    keys = checked[[*EVENT_KEYS, "model"]].itertuples(index=False, name=None)
    params = checked[["mean_c", "sd_c"]].to_numpy(dtype=float)
    fc = dict(zip(keys, params, strict=True))
    dates = _complete_dates(data.events)
    events = data.events[data.events["target_date"].isin(dates)]
    top = data.books.loc[data.books["level"] == 0, [*BUCKET_KEYS, "bid_price", "ask_price"]]
    table = events.merge(top, on=BUCKET_KEYS, how="left", validate="one_to_one")
    table = table.sort_values(BUCKET_KEYS).reset_index(drop=True)
    ladders = _ladders(data.books)
    table["asks"] = pd.Series(
        [ladders[key] for key in table[BUCKET_KEYS].itertuples(index=False, name=None)],
        dtype=object,
    )
    parts = []
    for (city, day), event in table.groupby(EVENT_KEYS, sort=False):
        part = event.copy()
        part["p_market"] = market_probs(event["bid_price"], event["ask_price"])
        part["overround"] = overround(event["bid_price"], event["ask_price"])
        for model in MODELS:
            mean_c, sd_c = fc[(city, day, model)]
            mean, sd = to_settlement_unit(float(mean_c), float(sd_c), str(event["unit"].iloc[0]))
            part[f"p_{model}"] = settlement_bucket_probs(
                event["lowest_degree"].tolist(), event["highest_degree"].tolist(), mean, sd
            )
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _event_scores(table: pd.DataFrame) -> pd.DataFrame:
    """Brier and log score of the market and of each model for every event."""
    n = len(table) // N_BUCKETS
    outcome = table["settled"].to_numpy().reshape(n, N_BUCKETS).argmax(axis=1)
    out = table.iloc[::N_BUCKETS][EVENT_KEYS].reset_index(drop=True)
    for name in ("market", *MODELS):
        probs = table[f"p_{name}"].to_numpy(dtype=float).reshape(n, N_BUCKETS)
        out[f"brier_{name}"] = brier_score_categorical(probs, outcome)
        out[f"log_{name}"] = log_score_categorical(probs, outcome, eps=LOG_FLOOR)
    return out


def _per_date(scores: pd.DataFrame, column: str, n_cities: int) -> Floats:
    days = scores["target_date"].astype(str).to_numpy()
    return mean_by_complete_date(days, scores["city"].to_numpy(), scores[column], n_cities)[1]


def score_comparison(table: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict[str, Any]:
    """Mean scores, the single test on EMOS minus market, and the secondary log score."""
    scores = _event_scores(table)
    n_cities = scores["city"].nunique()
    daily = {
        f"{rule}_{name}": _per_date(scores, f"{rule}_{name}", n_cities)
        for rule in ("brier", "log")
        for name in ("market", *MODELS)
    }
    days = np.arange(len(daily["brier_market"]))
    n = days.size
    dm = diebold_mariano(
        daily["brier_emos"], daily["brier_market"], lags=newey_west_lags(n), hln=True
    )
    low, high, se = hac_interval(dm.mean_diff, dm.long_run_variance, n)
    boot = date_cluster_bootstrap(
        days, daily["brier_emos"] - daily["brier_market"], n_boot=n_boot, seed=seed
    )
    log_boot = date_cluster_bootstrap(
        days, daily["log_emos"] - daily["log_market"], n_boot=n_boot, seed=seed
    )
    return {
        "brier": {name: float(daily[f"brier_{name}"].mean()) for name in ("market", *MODELS)},
        "primary_test": {
            "test": "Diebold-Mariano, per-date Brier of EMOS minus market, two-sided",
            "mean_diff_emos_minus_market": dm.mean_diff,
            "statistic": dm.statistic,
            "p_value": dm.p_value,
            "n_dates": dm.n,
            "newey_west_lags": dm.lags,
            "small_sample_correction": dm.hln,
            "hac_ci_95": [low, high],
            "hac_se": se,
            "minimum_detectable_difference": minimum_detectable_difference(
                se, n, power=ASSUMED_POWER
            ),
            "assumed_power_of_minimum_detectable_difference": ASSUMED_POWER,
            "standard_error_source": "this run",
            "secondary_bootstrap_ci_95": [boot.ci_low, boot.ci_high],
        },
        "log_score": {
            "floor": LOG_FLOOR,
            **{name: float(daily[f"log_{name}"].mean()) for name in ("market", *MODELS)},
            "emos_minus_market": log_boot.estimate,
            "bootstrap_ci_95": [log_boot.ci_low, log_boot.ci_high],
        },
    }


def five_contract_rule(
    table: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED
) -> dict[str, Any]:
    """Buy 5 contracts of every bucket whose EMOS probability exceeds its cost, fee included.

    The cost is what walking the ask ladder for 5 contracts pays, per contract. ``gap`` is the
    hit rate minus the average price minus the fee, pooled over entries; its interval resamples
    whole dates, dates without an entry included. Descriptive: no test hangs on it.
    """
    entries = []
    short = 0
    rows = zip(
        table["target_date"],
        table["asks"],
        table["taker_fee_rate"].to_numpy(dtype=float),
        table["p_emos"].to_numpy(dtype=float),
        table["settled"].to_numpy(dtype=float),
        strict=True,
    )
    for day, asks, rate, prob, won in rows:
        fill = buy_contracts(asks, CONTRACTS, float(rate))
        if not isinstance(fill, LadderBuy):
            short += 1
            continue
        if prob > fill.cost / CONTRACTS:
            entries.append((day, float(won), fill.average_price, fill.fee / CONTRACTS))
    bought = pd.DataFrame(entries, columns=["target_date", "won", "ask", "fee"])
    bought["net"] = bought["won"] - bought["ask"] - bought["fee"]
    dates = sorted(table["target_date"].unique())
    daily = bought.groupby("target_date")["net"].agg(["sum", "count"]).reindex(dates, fill_value=0)
    n = len(bought)
    interval = None
    if n:
        boot = date_cluster_bootstrap(
            np.arange(len(dates)),
            daily.to_numpy(dtype=float),
            statistic=lambda v: float(v[:, 0].sum() / v[:, 1].sum()) if v[:, 1].sum() else np.nan,
            n_boot=n_boot,
            seed=seed,
        )
        # A resample with no entry has no ratio; then no interval is reported.
        if not np.isnan(boot.replicates).any():
            interval = [boot.ci_low, boot.ci_high]
    return {
        "label": "descriptive",
        "contracts": CONTRACTS,
        "entries": n,
        "wins": int(bought["won"].sum()),
        "empty_dates": int((daily["count"] == 0).sum()),
        "not_enough_depth": short,
        "hit_rate": float(bought["won"].mean()) if n else None,
        "ask": float(bought["ask"].mean()) if n else None,
        "fee": float(bought["fee"].mean()) if n else None,
        "gap": float(bought["net"].mean()) if n else None,
        "gap_ci_95": interval,
    }


def execution_cost(data: MarketSlice, stakes: Sequence[float] = STAKES) -> list[dict[str, Any]]:
    """Average fill price above the best ask when spending each stake on one bucket.

    Every bucket of every complete event is one book; the stored ladders stop at 10 levels, so
    "not filled" means not within those levels. ``mean_slippage`` averages the books each stake
    fills, a set that shrinks as the stake grows; ``mean_slippage_same_books`` holds the set
    fixed at the books that fill the largest stake.
    """
    rates = data.events.set_index(BUCKET_KEYS)["taker_fee_rate"]
    ladders = _ladders(data.books)
    slippage = np.full((len(ladders), len(stakes)), np.nan)
    for i, (key, levels) in enumerate(ladders.items()):
        for j, stake in enumerate(stakes):
            fill = buy_stake(levels, stake, float(rates.loc[key]))
            if isinstance(fill, LadderBuy):
                slippage[i, j] = fill.average_price - levels[0].price
    filled = ~np.isnan(slippage)
    same = filled[:, int(np.argmax(stakes))]

    def mean(values: Floats) -> float | None:
        return float(values.mean()) if values.size else None

    return [
        {
            "stake": stake,
            "n_books": len(ladders),
            "share_filled": float(filled[:, j].mean()),
            "mean_slippage": mean(slippage[filled[:, j], j]),
            "mean_slippage_same_books": mean(slippage[same & filled[:, j], j]),
        }
        for j, stake in enumerate(stakes)
    ]


def stale_quote_error(data: MarketSlice, max_hours: int = MAX_STALE_HOURS) -> list[dict[str, Any]]:
    """Mean absolute gap between a quote ``h`` hours old and the quote at the decision.

    ``h`` hours old means aged at least ``h`` and under ``h + 1`` hours; the reference is the
    quote under one hour old. Buckets with no quote in an hour are not filled in.
    """
    events = data.events.loc[data.events["complete_book"], BUCKET_KEYS]
    hourly = data.hourly.merge(events, on=BUCKET_KEYS)
    now = hourly[hourly["hours_before"] == 0]
    out = []
    for hours in range(1, max_hours + 1):
        both = hourly[hourly["hours_before"] == hours].merge(
            now, on=BUCKET_KEYS, suffixes=("_old", "_now"), validate="one_to_one"
        )
        mid_error = ask_error = None
        if len(both):
            old = mids(both["bid_price_old"], both["ask_price_old"])
            new = mids(both["bid_price_now"], both["ask_price_now"])
            mid_error = float(np.abs(old - new).mean())
            ask_error = float((both["ask_price_old"] - both["ask_price_now"]).abs().mean())
        out.append(
            {
                "hours_old": hours,
                "n": len(both),
                "mean_abs_mid_error": mid_error,
                "mean_abs_ask_error": ask_error,
            }
        )
    return out


def kelly_stakes(table: pd.DataFrame, fraction: float = KELLY_FRACTION) -> dict[str, Any]:
    """Share of bankroll staked per event, sizing its buckets jointly against one at a time.

    Probabilities are EMOS, costs are the best ask plus fee, and no position is held. Joint
    sizing may buy any bucket; separate sizing buys those whose probability exceeds the cost.
    Stakes only: nothing here looks at which bucket settled.
    """
    joint, separate = [], []
    for _, event in table.groupby(EVENT_KEYS, sort=False):
        probs = event["p_emos"].to_numpy(dtype=float)
        asks = np.array([levels[0].price for levels in event["asks"]])
        costs = asks + np.array(
            [
                taker_fee(price, 1.0, float(rate))
                for price, rate in zip(asks, event["taker_fee_rate"], strict=True)
            ]
        )
        usable = costs < 1.0
        sized = joint_kelly(
            probs, np.eye(len(probs))[usable], costs[usable], cash=1.0, fraction=fraction
        )
        shares = sized.contracts * costs[usable]
        joint.append((shares.sum(), int((shares > 1e-9).sum())))
        single = [
            kelly_fraction(min(p, 1.0), c, fraction)
            for p, c in zip(probs[usable], costs[usable], strict=True)
        ]
        separate.append((sum(single), sum(f > 0.0 for f in single)))
    return {
        "fraction": fraction,
        "n_events": len(joint),
        "mean_stake_share_joint": float(np.mean([s for s, _ in joint])),
        "mean_stake_share_separate": float(np.mean([s for s, _ in separate])),
        "mean_positions_joint": float(np.mean([k for _, k in joint])),
        "mean_positions_separate": float(np.mean([k for _, k in separate])),
    }


def compare_market(
    data: MarketSlice, forecasts: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED
) -> dict[str, Any]:
    """Every result of the study, as a JSON-ready dictionary."""
    table = bucket_table(data, forecasts)
    dates = sorted(table["target_date"].unique())
    left_out = sorted(set(data.events["target_date"]) - set(dates))
    return {
        "sample": {
            "n_dates": len(dates),
            "n_events": len(table) // N_BUCKETS,
            "first_date": str(dates[0]),
            "last_date": str(dates[-1]),
            "dates_left_out": [str(d) for d in left_out],
        },
        **score_comparison(table, n_boot=n_boot, seed=seed),
        "mean_overround": float(table["overround"].iloc[::N_BUCKETS].mean()),
        "five_contract_rule": five_contract_rule(table, n_boot=n_boot, seed=seed),
        "execution_cost": execution_cost(data),
        "stale_quotes": stale_quote_error(data),
        "kelly": kelly_stakes(table),
    }


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args], capture_output=True, check=False, text=True
    )


def analysis_plan_commit(repo_root: Path) -> str:
    """Hash of the commit that last changed the analysis plan.

    Raises ``RuntimeError`` if the plan file is missing, untracked or has uncommitted changes.
    """
    if not (repo_root / PLAN_PATH).is_file():
        raise RuntimeError(f"{PLAN_PATH} is missing: write and commit the plan first")
    status = _git(repo_root, "status", "--porcelain", "--", PLAN_PATH)
    if status.returncode != 0:
        raise RuntimeError(f"git status failed: {status.stderr.strip()}")
    if status.stdout.strip():
        raise RuntimeError(f"{PLAN_PATH} has uncommitted changes: commit the plan first")
    # An ignored file shows no status, so ask for tracking separately.
    if _git(repo_root, "ls-files", "--error-unmatch", "--", PLAN_PATH).returncode != 0:
        raise RuntimeError(f"{PLAN_PATH} is not tracked: commit the plan first")
    log = _git(repo_root, "log", "-1", "--format=%H", "--", PLAN_PATH)
    if log.returncode != 0 or not log.stdout.strip():
        raise RuntimeError(f"no commit holds {PLAN_PATH}: {log.stderr.strip()}")
    return log.stdout.strip()


def run(
    slice_dir: Path,
    sample_dir: Path,
    out_path: Path,
    repo_root: Path,
    n_boot: int = N_BOOT,
) -> None:
    """Run the study on the slice in ``slice_dir``, with the forecast built from ``sample_dir``.

    Refuses before reading any data unless the analysis plan in ``repo_root`` is committed.
    """
    plan_commit = analysis_plan_commit(repo_root)
    data = load_market_slice(slice_dir)
    forecasts = public_forecast(sample_dir, data.events[EVENT_KEYS])  # keys only
    result = compare_market(data, forecasts, n_boot=n_boot)
    inputs = [*(slice_dir / f for f in SLICE_FILES), *(sample_dir / f for f in INPUT_FILES)]
    out = {
        "analysis_plan_commit": plan_commit,
        "forecast_frame_sha256": frame_sha256(forecasts),
        "input_sha256": {path.name: sha256_file(path) for path in inputs},
        **result,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    sample_dir = REPO_ROOT / "data" / "sample"
    ap = argparse.ArgumentParser(description="Public forecasts against market prices.")
    ap.add_argument("--slice-dir", type=Path, default=sample_dir / SLICE_DIR)
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "market_comparison.json")
    args = ap.parse_args(argv)
    run(args.slice_dir, sample_dir, args.out, REPO_ROOT)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
