"""The resampling study on small hand-made inputs, and short runs on the committed data."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from weather_pm_quant.studies import resampling as rs

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def _write(tmp_path: Path, days: list[date], observed: list[float], forecast: list[float]) -> Path:
    n = len(days)
    known = pd.to_datetime(days, utc=True) + pd.Timedelta(days=1, hours=12)
    pd.DataFrame(
        {
            "station": ["KLGA"] * n,
            "city": ["New York"] * n,
            "local_date": days,
            "tmax_c": observed,
            "known_at_utc": known,
        }
    ).to_parquet(tmp_path / "metar_tmax.parquet", index=False)
    pd.DataFrame(
        {"city": ["New York"] * n, "target_local_date": days, "tmax_c": forecast}
    ).to_parquet(tmp_path / "openmeteo_airport_dayahead_tmax.parquet", index=False)
    return tmp_path


def _days(n: int) -> list[date]:
    return [date(2024, 1, 1) + timedelta(days=i) for i in range(n)]


def test_holdout_dates_never_enter_the_panel(tmp_path: Path) -> None:
    days = [date(2026, 8, 22), date(2026, 8, 23), date(2026, 8, 24), date(2026, 9, 1)]
    panel = rs.load_panel(_write(tmp_path, days, [16.1, 20.0, 40.0, 40.0], [15.1, 22.5, 0.0, 0.0]))
    assert date(2026, 8, 24) == rs.HOLDOUT_START
    assert panel["local_date"].tolist() == days[:2]
    assert panel["error_c"].tolist() == [1.0, -2.5]  # 16.1 - 15.1 is exactly 1 after rounding


def test_threshold_rows_are_strict_exceedances() -> None:
    panel = pd.DataFrame({"local_date": [date(2026, 1, 1)], "error_c": [1.0]})
    values, day = rs.threshold_rows(panel)
    assert values.tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]  # offsets -2, -1, 0, 1, 2
    assert day.tolist() == [date(2026, 1, 1).toordinal()] * 5


def test_power_by_length_on_hand_made_series() -> None:
    steady = np.tile([1.0, 1.2], 30)  # clearly above zero in every block
    flat = np.tile([1.0, -1.0], 30)  # mean zero in every block of even length
    up = rs.power_by_length(steady, _days(60), lengths=(10, 25))
    assert up["lengths"] == [10, 25]
    assert up["share_rejecting"] == [1.0, 1.0]
    assert up["n_blocks"] == [51, 36]
    assert up["n_non_overlapping"] == [6, 2]
    assert up["full_mean_diff"] == pytest.approx(1.1)
    assert rs.power_by_length(flat, _days(60), lengths=(10,))["share_rejecting"] == [0.0]
    assert rs.power_by_length(np.zeros(20), _days(20), lengths=(10,))["share_rejecting"] == [0.0]


def test_power_takes_contiguous_blocks() -> None:
    # Zero-variation first half, clear signal second half: only the later blocks can reject.
    series = np.concatenate([np.zeros(20), np.tile([1.0, 1.2], 10)])
    res = rs.power_by_length(series, _days(40), lengths=(20,))
    assert 0.0 < res["share_rejecting"][0] < 1.0


@pytest.mark.parametrize(
    "series, lengths",
    [([1.0, 2.0, 3.0], (4,)), ([1.0, np.nan, 2.0], (3,)), ([1.0, 2.0, 3.0], (2,))],
)
def test_power_validation(series: list[float], lengths: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        rs.power_by_length(series, _days(len(series)), lengths=lengths)


@pytest.mark.parametrize(
    "dates",
    [
        [date(2026, 8, 22), date(2026, 8, 23), date(2026, 8, 24)],  # one date too late
        [date(2024, 1, 2), date(2024, 1, 1), date(2024, 1, 3)],  # out of order
        [date(2024, 1, 1), date(2024, 1, 1), date(2024, 1, 3)],  # repeated
        [date(2024, 1, 1), date(2024, 1, 2)],  # too few
    ],
)
def test_power_refuses_bad_dates(dates: list[date]) -> None:
    with pytest.raises(ValueError):
        rs.power_by_length([1.0, 2.0, 3.0], dates, lengths=(3,))


def test_power_accepts_the_last_date_before_the_holdout() -> None:
    dates = [date(2026, 8, 21), date(2026, 8, 22), date(2026, 8, 23)]
    assert rs.power_by_length([1.0, 1.2, 1.0], dates, lengths=(3,))["n_blocks"] == [1]


def test_weekday_family_finds_a_hand_made_monday_shift() -> None:
    days = [date(2024, 1, 1) + timedelta(days=i) for i in range(20 * 7)]  # starts on a Monday
    error = [(3.0 if d.weekday() == 0 else 0.0) + 0.1 * (i % 5) for i, d in enumerate(days)]
    panel = pd.DataFrame({"city": "New York", "local_date": days, "error_c": error})
    res = rs.weekday_family(panel)
    assert [t["weekday"] for t in res["tests"]] == list(rs.WEEKDAYS)
    monday = res["tests"][0]
    on = [e for d, e in zip(days, error, strict=True) if d.weekday() == 0]
    off = [e for d, e in zip(days, error, strict=True) if d.weekday() != 0]
    assert monday["diff_c"] == pytest.approx(np.mean(on) - np.mean(off))
    assert monday["rejected_holm"] and monday["rejected_bh"] and monday["rejected_raw"]
    assert res["n_holm"] <= res["n_bh"] <= res["n_raw"]
    assert monday["n_dates"] == 140


def test_placebo_shows_the_row_shuffle_failing_on_fully_shared_days() -> None:
    # 60 dates, each with ten identical rows: rows are far from independent.
    values = np.repeat(np.tile([0.0, 1.0], 30), 10)
    day = np.repeat(np.arange(60), 10)
    res = rs.placebo(values, day, n_sim=200)
    assert res["entry_shuffle"]["rate"] > 0.2
    assert res["date_shuffle"]["rate"] < 0.1


def test_week_placebo_needs_the_week_shuffle_when_weeks_are_shared() -> None:
    # 60 weeks of 7 dates, the same value all week: dates are far from independent.
    values = np.repeat(np.tile([0.0, 1.0], 30), 7)
    res = rs.week_placebo(values, np.arange(420) + 738000, n_sim=200)
    assert res["n_weeks"] == 60
    assert res["date_shuffle"]["rate"] > 0.3
    assert res["week_shuffle"]["rate"] < 0.1


def test_study_on_the_committed_data() -> None:
    res = rs.run(SAMPLE, n_sim=20)
    assert res["sample"]["last_date"] < "2026-08-24"
    assert len(res["weekday"]["tests"]) == 21
    assert res["power"] is None
    series = np.tile([1.0, 1.2], 300)
    with_power = rs.run(SAMPLE, series, _days(series.size), n_sim=20)
    assert with_power["power"]["share_rejecting"] == [1.0] * len(rs.LENGTHS)
    with pytest.raises(ValueError):
        rs.run(SAMPLE, score_diff=series, n_sim=20)


def test_written_power_uses_the_skill_study_differences(tmp_path: Path) -> None:
    rs.write(SAMPLE, tmp_path / "r.json", n_sim=10)
    power = json.loads((tmp_path / "r.json").read_text())["power"]
    skill = json.loads((SAMPLE.parents[1] / "reports" / "airport_skill.json").read_text())
    test = skill["honest"]["dm_test"]
    assert power["n_dates"] == test["n_dates"]
    assert power["full_mean_diff"] == pytest.approx(test["mean_diff_emos_minus_raw"], abs=2e-5)
