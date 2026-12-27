"""Collector health checks over a run log."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from weather_pm_quant.ingest.health import (
    Alert,
    AlertKind,
    HealthThresholds,
    RunRecord,
    RunStatus,
    check_health,
)

T0 = datetime(2024, 1, 1, tzinfo=UTC)
HOUR = timedelta(hours=1)
MINUTE = timedelta(minutes=1)
SECOND = timedelta(seconds=1)
TH = HealthThresholds()


def _slot(k: int) -> datetime:
    return T0 + k * HOUR


def _run(k: int, collector: str = "collector_a") -> RunRecord:
    """A healthy run of slot ``k``."""
    finished = _slot(k) + 3 * MINUTE
    return RunRecord(
        collector, _slot(k), finished, RunStatus.SUCCESS, 100, finished - timedelta(minutes=20)
    )


def _failed(k: int) -> RunRecord:
    return replace(_run(k), status=RunStatus.FAILURE, row_count=0, newest_data_at=None)


def _frozen(k: int, since: int) -> RunRecord:
    """A run that reports success but whose newest data stopped at slot ``since``."""
    return replace(_run(k), newest_data_at=_slot(since))


def _log(n: int, skip: Collection[int] = ()) -> list[RunRecord]:
    return [_run(k) for k in range(n) if k not in skip]


def _now(n: int) -> datetime:
    """Just after the run of slot ``n - 1`` finished."""
    return _slot(n - 1) + 5 * MINUTE


def _only(alerts: list[Alert]) -> Alert:
    assert len(alerts) == 1, alerts
    return alerts[0]


def _assert_first_seen(log: list[RunRecord], alert: Alert) -> None:
    """The alert appears at ``detected_at`` and not one second earlier."""
    before = check_health(log, alert.detected_at - SECOND)
    at = check_health(log, alert.detected_at)
    assert alert.kind not in [a.kind for a in before]
    assert alert.kind in [a.kind for a in at]


class TestCleanAndCausal:
    def test_healthy_log_raises_nothing(self) -> None:
        assert check_health(_log(48), _now(48)) == []
        assert check_health([], _now(48)) == []

    def test_runs_that_finish_after_now_are_not_read(self) -> None:
        log = _log(20) + [_failed(k) for k in range(20, 23)]
        assert check_health(log, _now(20)) == []

    def test_polling_and_one_late_look_see_the_same_incidents(self) -> None:
        log = _log(30, skip={12, 13}) + [_failed(k) for k in range(30, 34)]
        log += [_frozen(k, 33) for k in range(34, 42)]

        def ids(alerts: list[Alert]) -> set[tuple[AlertKind, datetime, datetime]]:
            return {(a.kind, a.started_at, a.detected_at) for a in alerts}

        polled: set[tuple[AlertKind, datetime, datetime]] = set()
        for k in range(1, 85):
            polled |= ids(check_health(log, T0 + k * HOUR / 2))
        assert polled == ids(check_health(log, _now(42)))
        assert len(polled) == 3

    def test_naive_now_is_refused(self) -> None:
        with pytest.raises(ValueError, match="timezone"):
            check_health(_log(3), datetime(2024, 1, 2))


class TestMissedRuns:
    def test_one_missed_slot_is_detected_after_the_grace_period(self) -> None:
        log = _log(20, skip={10})
        alert = _only(check_health(log, _now(20)))
        assert alert.kind is AlertKind.MISSED_RUN
        assert (alert.started_at, alert.detected_at) == (_slot(10), _slot(10) + TH.grace)
        assert alert.n_runs == 1 and not alert.ongoing
        _assert_first_seen(log, alert)

    def test_silence_at_the_end_of_the_log_is_one_ongoing_incident(self) -> None:
        alert = _only(check_health(_log(10), _slot(15) + TH.grace))
        assert alert.kind is AlertKind.MISSED_RUN
        assert (alert.started_at, alert.n_runs, alert.ongoing) == (_slot(10), 6, True)

    def test_a_run_finishing_after_the_grace_period_counts_as_missed(self) -> None:
        log = _log(20)
        log[10] = replace(log[10], finished_at=_slot(10) + TH.grace + SECOND)
        assert _only(check_health(log, _now(20))).kind is AlertKind.MISSED_RUN


class TestRepeatedFailure:
    def test_below_the_threshold_is_quiet(self) -> None:
        log = [*_log(20), _failed(20), _failed(21), _run(22)]
        assert check_health(log, _now(23)) == []

    def test_a_long_streak_is_one_alert_detected_at_the_third_failure(self) -> None:
        log = _log(20) + [_failed(k) for k in range(20, 30)]
        alert = _only(check_health(log, _now(30)))
        assert alert.kind is AlertKind.REPEATED_FAILURE
        assert (alert.started_at, alert.detected_at) == (_slot(20), log[22].finished_at)
        assert (alert.n_runs, alert.ongoing) == (10, True)
        _assert_first_seen(log, alert)

    def test_a_success_separates_two_incidents(self) -> None:
        log = _log(20) + [_failed(k) for k in (20, 21, 22)] + [_run(23)]
        log += [_failed(k) for k in (24, 25, 26)]
        alerts = check_health(log, _now(27))
        assert [a.started_at for a in alerts] == [_slot(20), _slot(24)]
        assert [a.ongoing for a in alerts] == [False, True]


class TestStaleData:
    def test_success_with_old_data_is_reported(self) -> None:
        log = _log(20) + [_frozen(k, 19) for k in range(20, 30)]
        assert all(r.status is RunStatus.SUCCESS and r.row_count == 100 for r in log)
        alert = _only(check_health(log, _now(30)))
        assert alert.kind is AlertKind.STALE_DATA
        # Data frozen at slot 19 is first more than three hours old at the run of slot 22.
        assert (alert.started_at, alert.detected_at) == (_slot(22), log[22].finished_at)
        assert alert.ongoing
        _assert_first_seen(log, alert)

    def test_a_success_with_no_data_time_is_stale(self) -> None:
        log = [*_log(20), replace(_run(20), newest_data_at=None)]
        assert _only(check_health(log, _now(21))).kind is AlertKind.STALE_DATA

    def test_a_failure_in_between_does_not_split_the_incident(self) -> None:
        log = _log(20) + [_frozen(k, 19) for k in (23, 24)] + [_failed(25), _frozen(26, 19)]
        log += [_run(20), _run(21), _run(22)]
        alert = _only(check_health(log, _now(27)))
        assert (alert.started_at, alert.n_runs) == (_slot(23), 3)

    def test_fresh_data_ends_the_incident(self) -> None:
        log = _log(20) + [_frozen(k, 19) for k in range(20, 26)] + [_run(26)]
        assert not _only(check_health(log, _now(27))).ongoing


class TestRowCountDrop:
    @staticmethod
    def _rows(counts: list[int]) -> list[RunRecord]:
        return [replace(_run(k), row_count=n) for k, n in enumerate(counts)]

    def test_a_drop_longer_than_the_baseline_stays_one_incident(self) -> None:
        log = self._rows([100] * 30 + [20] * 60)
        alert = _only(check_health(log, _now(90)))
        assert alert.kind is AlertKind.ROW_COUNT_DROP
        assert (alert.started_at, alert.detected_at) == (_slot(30), log[30].finished_at)
        assert (alert.n_runs, alert.ongoing) == (60, True)
        _assert_first_seen(log, alert)

    def test_recovery_separates_two_drops(self) -> None:
        log = self._rows([100] * 30 + [20] * 3 + [100] * 3 + [10] * 3)
        alerts = check_health(log, _now(39))
        assert [a.started_at for a in alerts] == [_slot(30), _slot(36)]

    def test_small_dips_and_short_history_are_quiet(self) -> None:
        assert check_health(self._rows([100] * 30 + [60]), _now(31)) == []
        assert check_health(self._rows([100] * (TH.min_baseline_runs - 1) + [0]), _now(8)) == []


def test_collectors_are_judged_separately() -> None:
    log = _log(20, skip={5}) + [_run(k, "collector_b") for k in range(20)]
    assert _only(check_health(log, _now(20))).collector == "collector_a"


def test_thresholds_are_parameters() -> None:
    log = [*_log(20), _failed(20), _failed(21)]
    strict = HealthThresholds(failure_streak=2)
    assert _only(check_health(log, _now(22), strict)).kind is AlertKind.REPEATED_FAILURE
