"""The two descriptive tables, on values worked out by hand."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from weather_pm_quant.ingest.market_slice import COLUMNS, MarketSlice
from weather_pm_quant.studies import descriptives

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"


def _slice(settled: tuple[bool, bool]) -> MarketSlice:
    key = ("London", date(2030, 1, 1))
    events = pd.DataFrame(
        [(*key, i, None, None, "C", won, 0.05, True) for i, won in enumerate(settled)],
        columns=COLUMNS["events"],
    )
    # Mids 0.8 and 0.6. Their squares sum to 1, so the power method gives 0.64 and 0.36;
    # dividing by their sum gives 4/7 and 3/7.
    books = pd.DataFrame(
        [(*key, 0, 0, 0.79, 1.0, 0.81, 1.0, 1), (*key, 1, 0, 0.59, 1.0, 0.61, 1.0, 1)],
        columns=COLUMNS["books"],
    )
    return MarketSlice(events, books, pd.DataFrame(columns=COLUMNS["hourly"]))


def test_devig_gap_by_hand_and_without_outcomes() -> None:
    res = descriptives.devig_gap(_slice((True, False)))
    assert (res["n_events"], res["n_buckets"]) == (1, 2)
    assert res["mean_overround"] == pytest.approx(0.4)
    assert res["mean_abs_diff"] == pytest.approx(0.64 - 4 / 7)
    assert res["max_abs_diff"] == pytest.approx(0.64 - 4 / 7)
    assert descriptives.devig_gap(_slice((False, True))) == res


def test_publication_delay_by_hand() -> None:
    cycle = pd.Series(pd.to_datetime(["2030-01-01T00:00Z"] * 4))
    delay = pd.to_timedelta([2, 3, 4, 8], unit="h")
    times = pd.DataFrame({"cycle_time_utc": cycle, "last_modified_utc": cycle + delay})
    res = descriptives.publication_delay(times)
    assert res["n_cycles"] == 4
    assert res["median_hours"] == pytest.approx(3.5)
    assert res["p95_hours"] == pytest.approx(7.4)
    assert res["max_hours"] == 8.0
    assert (res["assumed_hours"], res["n_over_assumed"]) == (6.0, 1)


def test_committed_tables_are_those_of_the_committed_data(tmp_path: Path) -> None:
    descriptives.run(SAMPLE, tmp_path / "d.json")
    new = json.loads((tmp_path / "d.json").read_text())
    held = json.loads((SAMPLE.parents[1] / "reports" / "descriptives.json").read_text())
    for part, values in held.items():
        assert new[part] == pytest.approx(values), part
