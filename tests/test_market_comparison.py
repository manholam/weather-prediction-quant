"""The market comparison on a small hand-made slice and hand-made forecast distributions."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from airport_sample import DAY_AHEAD, write_airport_sample

from weather_pm_quant.ingest.market_slice import (
    COLUMNS,
    MarketSlice,
    decision_time,
    validate_market_slice,
)
from weather_pm_quant.studies import market_comparison as mc
from weather_pm_quant.studies.public_forecast import frame_sha256, public_forecast

CITIES = ("New York", "Chicago", "London")
DAYS = tuple(date(2030, 1, 1) + timedelta(days=i) for i in range(4))
MISSING = ("Chicago", DAYS[0])
COST = 0.10 + 0.05 * 0.10 * 0.90  # ask plus fee of every hand-made bucket


def _slice() -> MarketSlice:
    events, books, hourly = [], [], []
    for city in CITIES:
        unit = "C" if city == "London" else "F"
        width = 1 if unit == "C" else 2
        start = 10 if unit == "C" else 60
        for day in DAYS:
            complete = (city, day) != MISSING
            for i in range(11):
                low = None if i == 0 else start + (i - 1) * width
                high = None if i == 10 else start + i * width - 1
                events.append((city, day, i, low, high, unit, i == 5, 0.05, complete))
                if not complete:
                    continue
                books.append((city, day, i, 0, 0.08, 50.0, 0.10, 100.0, 1))
                hourly.append((city, day, i, 0, 0.08, 50.0, 0.10, 100.0, 1))
                hourly.append((city, day, i, 1, 0.10, 50.0, 0.12, 100.0, 61))
    frame = pd.DataFrame(events, columns=COLUMNS["events"])
    for column in ("lowest_degree", "highest_degree"):
        frame[column] = frame[column].astype("Int64")
    data = MarketSlice(
        frame,
        pd.DataFrame(books, columns=COLUMNS["books"]),
        pd.DataFrame(hourly, columns=COLUMNS["hourly"]),
    )
    validate_market_slice(data)
    return data


def _forecasts() -> pd.DataFrame:
    """Means at the middle of bucket 5 (in Celsius), moved a little from day to day."""
    rows = []
    for city in CITIES:
        for k, day in enumerate(DAYS):
            centre = 14.0 if city == "London" else (68.5 - 32.0) * 5.0 / 9.0
            for model, sd in (("emos", 1.0), ("climatology", 4.0)):
                rows.append((city, day, model, centre + 0.2 * k, sd, decision_time(city, day)))
    return pd.DataFrame(rows, columns=list(mc.FORECAST_COLUMNS))


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return mc.compare_market(_slice(), _forecasts(), n_boot=200)


def test_only_complete_dates_are_scored(result: dict) -> None:
    sample = result["sample"]
    assert sample["n_dates"] == 3
    assert sample["n_events"] == 9
    assert sample["dates_left_out"] == [str(DAYS[0])]


def test_market_score_of_equal_mids(result: dict) -> None:
    # Eleven equal mids give 1/11 each: Brier = (10/11)^2 + 10 * (1/11)^2 = 10/11.
    assert result["brier"]["market"] == pytest.approx(10 / 11)
    assert result["brier"]["emos"] < result["brier"]["climatology"] < 1.0
    assert result["mean_overround"] == pytest.approx(11 * 0.09 - 1)


def test_one_test_with_its_interval(result: dict) -> None:
    primary = result["primary_test"]
    diff = result["brier"]["emos"] - result["brier"]["market"]
    assert primary["mean_diff_emos_minus_market"] == pytest.approx(diff)
    low, high = primary["hac_ci_95"]
    assert low < diff < high < 0.0
    assert 0.0 <= primary["p_value"] <= 1.0
    assert primary["minimum_detectable_difference"] > 0.0
    assert primary["assumed_power_of_minimum_detectable_difference"] == 0.8
    assert primary["standard_error_source"] == "this run"
    assert result["log_score"]["floor"] == mc.LOG_FLOOR


def test_five_contract_rule(result: dict) -> None:
    rule = result["five_contract_rule"]
    # With sd 1 C only the settled bucket and perhaps its neighbours clear the cost.
    assert rule["label"] == "descriptive"
    assert rule["entries"] >= 9
    assert rule["wins"] == 9
    assert rule["ask"] == pytest.approx(0.10)
    assert rule["fee"] == pytest.approx(COST - 0.10)
    assert rule["gap"] == pytest.approx(rule["wins"] / rule["entries"] - COST)
    assert rule["empty_dates"] == 0
    assert rule["not_enough_depth"] == 0


def test_rule_with_no_entry_reports_no_gap() -> None:
    data = _slice()
    data.books["ask_price"] = 0.999
    rule = mc.five_contract_rule(mc.bucket_table(data, _forecasts()), n_boot=50)
    assert rule["entries"] == 0
    assert rule["empty_dates"] == 3
    assert rule["gap"] is None and rule["gap_ci_95"] is None


def test_rule_counts_books_that_cannot_fill_five_contracts() -> None:
    data = _slice()
    data.books["ask_size"] = 4.0
    rule = mc.five_contract_rule(mc.bucket_table(data, _forecasts()), n_boot=50)
    assert rule["not_enough_depth"] == 9 * 11
    assert rule["entries"] == 0


def test_execution_cost_against_stake() -> None:
    rows = {r["stake"]: r for r in mc.execution_cost(_slice(), stakes=(5.0, 50.0))}
    assert rows[5.0]["share_filled"] == 1.0
    assert rows[5.0]["mean_slippage"] == pytest.approx(0.0)
    assert rows[50.0]["share_filled"] == 0.0  # 100 contracts cost 10.45 dollars
    assert rows[50.0]["mean_slippage"] is None


def test_stale_quote_error() -> None:
    rows = mc.stale_quote_error(_slice(), max_hours=2)
    assert rows[0]["hours_old"] == 1
    assert rows[0]["n"] == 11 * 11
    assert rows[0]["mean_abs_mid_error"] == pytest.approx(0.02)
    assert rows[0]["mean_abs_ask_error"] == pytest.approx(0.02)
    assert rows[1] == {
        "hours_old": 2,
        "n": 0,
        "mean_abs_mid_error": None,
        "mean_abs_ask_error": None,
    }


def test_joint_and_separate_kelly_report_stakes_only(result: dict) -> None:
    kelly = result["kelly"]
    assert kelly["fraction"] == 0.1
    assert 0.0 < kelly["mean_stake_share_joint"] <= 0.1 + 1e-9
    assert kelly["mean_stake_share_separate"] > 0.0
    assert not any("profit" in key or "growth" in key for key in kelly)


def test_a_forecast_known_after_the_decision_is_refused() -> None:
    late = _forecasts()
    late["known_at_utc"] = late["known_at_utc"] + pd.Timedelta(seconds=1)
    with pytest.raises(ValueError, match="after its decision"):
        mc.bucket_table(_slice(), late)


def test_a_missing_or_repeated_forecast_is_refused() -> None:
    with pytest.raises(ValueError, match="missing"):
        mc.bucket_table(_slice(), _forecasts().iloc[:-1])
    twice = pd.concat([_forecasts(), _forecasts().iloc[[0]]])
    with pytest.raises(ValueError, match="duplicate"):
        mc.bucket_table(_slice(), twice)
    with pytest.raises(ValueError, match="columns"):
        mc.bucket_table(_slice(), _forecasts().drop(columns="sd_c"))


def _git(repo: Path, *args: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    done = subprocess.run(
        ["git", "-C", str(repo), *identity, *args], capture_output=True, check=True, text=True
    )
    return done.stdout.strip()


def _repo_with_plan(path: Path) -> tuple[Path, str]:
    """A repository whose plan was committed once, with a later commit that leaves it alone."""
    (path / "docs").mkdir(parents=True)
    _git(path, "init", "-q")
    (path / mc.PLAN_PATH).write_text("plan\n")
    _git(path, "add", mc.PLAN_PATH)
    _git(path, "commit", "-q", "-m", "plan")
    plan_commit = _git(path, "rev-parse", "HEAD")
    (path / "other.txt").write_text("x\n")
    _git(path, "add", "other.txt")
    _git(path, "commit", "-q", "-m", "later")
    return path, plan_commit


class TestPlanCommit:
    def test_is_the_commit_that_last_changed_the_plan(self, tmp_path: Path) -> None:
        repo, plan_commit = _repo_with_plan(tmp_path)
        assert mc.analysis_plan_commit(repo) == plan_commit

    def test_missing_plan_is_refused(self, tmp_path: Path) -> None:
        repo, _ = _repo_with_plan(tmp_path)
        (repo / mc.PLAN_PATH).unlink()
        with pytest.raises(RuntimeError, match="missing"):
            mc.analysis_plan_commit(repo)

    def test_untracked_plan_is_refused(self, tmp_path: Path) -> None:
        _git(tmp_path, "init", "-q")
        (tmp_path / "docs").mkdir()
        (tmp_path / mc.PLAN_PATH).write_text("plan\n")
        with pytest.raises(RuntimeError, match="uncommitted"):
            mc.analysis_plan_commit(tmp_path)

    def test_ignored_untracked_plan_is_refused(self, tmp_path: Path) -> None:
        _git(tmp_path, "init", "-q")
        (tmp_path / "docs").mkdir()
        (tmp_path / ".gitignore").write_text("docs/\n")
        (tmp_path / mc.PLAN_PATH).write_text("plan\n")
        with pytest.raises(RuntimeError, match="not tracked"):
            mc.analysis_plan_commit(tmp_path)

    @pytest.mark.parametrize("staged", [False, True])
    def test_changed_plan_is_refused(self, tmp_path: Path, staged: bool) -> None:
        repo, _ = _repo_with_plan(tmp_path)
        (repo / mc.PLAN_PATH).write_text("another plan\n")
        if staged:
            _git(repo, "add", mc.PLAN_PATH)
        with pytest.raises(RuntimeError, match="uncommitted"):
            mc.analysis_plan_commit(repo)


def _write_inputs(path: Path, root: Path) -> list[str]:
    """A hand-made slice in ``path`` and hand-made airport data under the repository ``root``."""
    data = _slice()
    data.events.to_parquet(path / "events.parquet", index=False)
    data.books.to_parquet(path / "decision_books.parquet", index=False)
    data.hourly.to_parquet(path / "hourly_top.parquet", index=False)
    write_airport_sample(root / "data" / "sample", date(2028, 11, 1), DAYS[-1])
    return ["--slice-dir", str(path), "--out", str(path / "out" / "result.json")]


def test_entry_point_builds_its_forecast_and_records_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, plan_commit = _repo_with_plan(tmp_path / "repo")
    monkeypatch.setattr(mc, "REPO_ROOT", repo)
    mc.main(_write_inputs(tmp_path, repo))
    result = json.loads((tmp_path / "out" / "result.json").read_text())
    assert result["analysis_plan_commit"] == plan_commit
    assert result["sample"]["n_dates"] == 3
    airport = repo / "data" / "sample"
    events = _slice().events
    frame = public_forecast(airport, events)
    assert result["forecast_frame_sha256"] == frame_sha256(frame)
    files = [airport / "metar_tmax.parquet", airport / DAY_AHEAD]
    names = ("events.parquet", "decision_books.parquet", "hourly_top.parquet")
    files += [tmp_path / name for name in names]
    assert result["input_sha256"] == {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files
    }


def test_entry_point_takes_no_forecast_argument(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        mc.main(["--forecasts", str(tmp_path / "f.parquet")])


def test_entry_point_refuses_without_a_plan_before_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    monkeypatch.setattr(mc, "REPO_ROOT", repo)

    def never(*args: object) -> None:
        raise AssertionError("data read before the plan guard")

    monkeypatch.setattr(mc, "public_forecast", never)
    monkeypatch.setattr(mc, "load_market_slice", never)
    with pytest.raises(RuntimeError, match="missing"):
        mc.main(_write_inputs(tmp_path, repo))
    assert not (tmp_path / "out").exists()
