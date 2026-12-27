"""The airport skill study and its deliberate look-ahead run, on hand-made data."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from airport_sample import DAY_AHEAD, SAME_DAY, write_airport_sample

from weather_pm_quant.store import Store
from weather_pm_quant.studies import airport_skill as ask

FIRST, LAST = date(2028, 1, 1), date(2029, 6, 30)
END = date(2029, 3, 31)


@pytest.fixture(scope="module")
def sample_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("airport")
    write_airport_sample(path, FIRST, LAST)
    return path


@pytest.fixture(scope="module")
def result(sample_dir: Path) -> dict[str, object]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ask, "LAST_SCORED_DATE", END)
        return ask.compare(sample_dir, n_boot=100)


def test_the_cut_off_before_the_market_slice() -> None:
    assert date(2026, 8, 23) == ask.LAST_SCORED_DATE


def test_nothing_after_the_cut_off_is_fitted_or_scored(
    sample_dir: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(ask, "LAST_SCORED_DATE", END)
    ask.run(sample_dir, tmp_path / "out.json", n_boot=50)
    out = json.loads((tmp_path / "out.json").read_text())
    assert out["honest"]["sample"]["last_scored_date"] == str(END)
    assert out["last_scored_date_allowed"] == str(END)
    for load in (ask.load_airport_store, ask.load_leaky_same_day_store):
        store = Store(tmp_path / load.__name__)
        load(store, sample_dir)
        assert max(ask.scored_forecasts(store)["date"]) == END


def test_only_the_leaky_loader_reads_the_same_day_file(sample_dir: Path, tmp_path: Path) -> None:
    same = pd.read_parquet(sample_dir / SAME_DAY)
    ahead = pd.read_parquet(sample_dir / DAY_AHEAD)
    for load, expected in ((ask.load_airport_store, ahead), (ask.load_leaky_same_day_store, same)):
        store = Store(tmp_path / load.__name__)
        load(store, sample_dir)
        held = store.as_of("forecasts", pd.Timestamp("2100-01-01", tz="UTC"))
        assert len(held) == len(expected)
        assert sorted(held["tmax_c"]) == sorted(expected["tmax_c"])


def test_both_runs_score_the_same_days_and_the_leak_looks_skilful(result: dict) -> None:
    honest, leaky = result["honest"], result["look_ahead"]
    assert leaky["sample"] == honest["sample"]
    for model in ("raw_nwp", "emos"):
        assert leaky["pooled_standardised_crps"][model] < honest["pooled_standardised_crps"][model]
        false = result["false_skill_from_look_ahead"][model]
        assert false == pytest.approx(
            1 - leaky["pooled_standardised_crps"][model] / honest["pooled_standardised_crps"][model]
        )
        assert false > 0
    assert result["false_skill_from_look_ahead"]["climatology"] == pytest.approx(0.0)
    assert "dm_test" in honest and "dm_test" not in leaky
    assert result["inputs"]["look_ahead"][1] == SAME_DAY


def test_the_long_lag_interval_is_wider_for_persistent_differences() -> None:
    diff = np.repeat(np.tile([-1.0, 0.5], 10), 20)  # runs of twenty days
    short, long = (ask.long_lag_interval(diff, lags)["hac_ci_95_mean_diff"] for lags in (1, 30))
    assert long[1] - long[0] > short[1] - short[0]
    assert ask.long_lag_interval(diff)["newey_west_lags"] == 30
