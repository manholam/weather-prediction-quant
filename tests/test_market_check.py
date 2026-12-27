"""The check that the committed market result still matches the committed data and code."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from weather_pm_quant.ingest.market_slice import EVENT_KEYS, load_market_slice
from weather_pm_quant.reporting import market_check as check
from weather_pm_quant.studies.public_forecast import public_forecast

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample"


@pytest.fixture(scope="module")
def rebuilt() -> pd.DataFrame:
    events = load_market_slice(SAMPLE / "polymarket").events[EVENT_KEYS]
    return public_forecast(SAMPLE, events)


def _result() -> dict[str, object]:
    out: dict[str, object] = json.loads((ROOT / check.RESULT).read_text())
    return out


def test_the_committed_result_is_current() -> None:
    assert check.check(ROOT) == []


def test_a_changed_input_is_reported(tmp_path: Path) -> None:
    shutil.copytree(SAMPLE, tmp_path / "sample")
    path = tmp_path / "sample" / "metar_tmax.parquet"
    path.write_bytes(path.read_bytes() + b"x")
    assert check.input_problems(_result(), tmp_path / "sample") == [
        "input metar_tmax.parquet differs from the one the market result was made from"
    ]


@pytest.mark.parametrize("changed", check.STUDY_CODE)
def test_changed_study_code_is_reported(tmp_path: Path, changed: str) -> None:
    for name in (check.PLAN, *check.STUDY_CODE):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, tmp_path / name)
    assert check.code_problems(tmp_path) == []
    (tmp_path / changed).write_text((tmp_path / changed).read_text() + "\n")
    assert check.code_problems(tmp_path) == [
        f"{changed} differs from the hash in the analysis plan"
    ]


def test_a_rebuilt_forecast_may_differ_only_in_its_last_digits(rebuilt: pd.DataFrame) -> None:
    recorded = ROOT / check.FORECASTS
    near = rebuilt.assign(mean_c=rebuilt["mean_c"] + 1e-9)
    assert check.forecast_problems(_result(), near, recorded) == []
    for column in ("mean_c", "sd_c"):
        moved = rebuilt.copy()
        moved.loc[7, column] += 1e-4
        assert check.forecast_problems(_result(), moved, recorded) == [
            f"the rebuilt forecasts differ from the recorded ones in {column}"
        ]


def test_other_events_and_an_edited_record_are_reported(
    rebuilt: pd.DataFrame, tmp_path: Path
) -> None:
    recorded = ROOT / check.FORECASTS
    assert check.forecast_problems(_result(), rebuilt.iloc[1:], recorded) == [
        "the rebuilt forecasts cover other events than the recorded ones"
    ]
    edited = tmp_path / "market_forecasts.csv"
    edited.write_text(recorded.read_text().replace("emos", "Emos", 1))
    assert check.forecast_problems(_result(), rebuilt, edited) == [
        "market_forecasts.csv is not the file of forecasts that the market result records"
    ]
