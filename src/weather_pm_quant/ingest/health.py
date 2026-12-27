"""Collector health: pure checks over a run log.

A run log holds one ``RunRecord`` per finished collector run. ``check_health`` looks only at
runs that had finished by ``now`` (passed in, never read from a clock) and returns one ``Alert``
per incident, not one per run:

* **missed run**: a scheduled slot with no run finished within the grace period (a late run
  counts). Slots are spaced ``interval`` apart from the first logged one, so a collector that has
  never run cannot be noticed;
* **repeated failure**: ``failure_streak`` or more failed runs in a row;
* **stale data**: a run reports success but its newest data is older than ``max_data_age`` (or it
  reports no data time);
* **row-count drop**: a successful run returns fewer than ``drop_fraction`` times the median of
  the recent successful runs. Dropped runs never enter that baseline, so a long drop stays one
  incident (and so does a permanent change of level).

``detected_at`` is the first instant at which the check could have raised the incident, and it
does not change when the check is run again later. All default thresholds are illustrative.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum


class RunStatus(StrEnum):
    SUCCESS = "success"
    FAILURE = "failure"


class AlertKind(StrEnum):
    MISSED_RUN = "missed_run"
    REPEATED_FAILURE = "repeated_failure"
    STALE_DATA = "stale_data"
    ROW_COUNT_DROP = "row_count_drop"


@dataclass(frozen=True)
class RunRecord:
    """One finished run. All times are timezone-aware."""

    collector: str
    scheduled_at: datetime
    finished_at: datetime
    status: RunStatus
    row_count: int
    newest_data_at: datetime | None


@dataclass(frozen=True)
class HealthThresholds:
    """Illustrative defaults for an hourly collector."""

    interval: timedelta = timedelta(hours=1)
    grace: timedelta = timedelta(minutes=20)
    failure_streak: int = 3
    max_data_age: timedelta = timedelta(hours=3)
    drop_fraction: float = 0.5
    baseline_runs: int = 24
    min_baseline_runs: int = 8


@dataclass(frozen=True)
class Alert:
    """One incident of one collector."""

    kind: AlertKind
    collector: str
    started_at: datetime  # scheduled time of the first affected run or slot
    detected_at: datetime
    n_runs: int  # affected runs or slots up to ``now``
    ongoing: bool  # nothing healthy has been seen since


# One entry per run or slot, in order: (scheduled time, when its verdict is known, is it bad).
_Verdicts = list[tuple[datetime, datetime, bool]]


def _incidents(
    kind: AlertKind, collector: str, verdicts: _Verdicts, streak: int = 1
) -> list[Alert]:
    """One alert for every run of at least ``streak`` consecutive bad entries."""
    alerts: list[Alert] = []
    bad: list[tuple[datetime, datetime]] = []

    def close(ongoing: bool) -> None:
        if len(bad) >= streak:
            alerts.append(Alert(kind, collector, bad[0][0], bad[streak - 1][1], len(bad), ongoing))
        bad.clear()

    for scheduled, known, is_bad in verdicts:
        if is_bad:
            bad.append((scheduled, known))
        else:
            close(ongoing=False)
    close(ongoing=True)
    return alerts


def _slots(runs: Sequence[RunRecord], now: datetime, th: HealthThresholds) -> _Verdicts:
    """Every slot whose deadline has passed; bad if no run finished for it in time."""
    first = runs[0].scheduled_at
    on_time = {
        round((r.scheduled_at - first) / th.interval)
        for r in runs
        if r.finished_at <= r.scheduled_at + th.grace
    }
    out: _Verdicts = []
    k = 0
    while (slot := first + k * th.interval) + th.grace <= now:
        out.append((slot, slot + th.grace, k not in on_time))
        k += 1
    return out


def _failures(runs: Sequence[RunRecord]) -> _Verdicts:
    return [(r.scheduled_at, r.finished_at, r.status is RunStatus.FAILURE) for r in runs]


def _staleness(runs: Sequence[RunRecord], th: HealthThresholds) -> _Verdicts:
    """Successful runs only: a failed run neither refreshes the data nor ends an incident."""
    return [
        (
            r.scheduled_at,
            r.finished_at,
            r.newest_data_at is None or r.finished_at - r.newest_data_at > th.max_data_age,
        )
        for r in runs
        if r.status is RunStatus.SUCCESS
    ]


def _drops(runs: Sequence[RunRecord], th: HealthThresholds) -> _Verdicts:
    """Successful runs against the median of the recent successful runs that were not drops."""
    baseline: list[int] = []
    out: _Verdicts = []
    for r in runs:
        if r.status is not RunStatus.SUCCESS:
            continue
        dropped = len(
            baseline
        ) >= th.min_baseline_runs and r.row_count < th.drop_fraction * statistics.median(
            baseline[-th.baseline_runs :]
        )
        if not dropped:
            baseline.append(r.row_count)
        out.append((r.scheduled_at, r.finished_at, dropped))
    return out


def check_health(
    log: Sequence[RunRecord], now: datetime, thresholds: HealthThresholds | None = None
) -> list[Alert]:
    """The incidents visible at ``now``, ordered by collector and detection time."""
    if now.utcoffset() is None:
        raise ValueError(f"now must be a timezone-aware datetime, got {now!r}")
    th = thresholds or HealthThresholds()
    by_collector: dict[str, list[RunRecord]] = {}
    for r in sorted(log, key=lambda r: (r.scheduled_at, r.finished_at)):
        if r.finished_at <= now:
            by_collector.setdefault(r.collector, []).append(r)
    alerts: list[Alert] = []
    for name, runs in by_collector.items():
        alerts += _incidents(AlertKind.MISSED_RUN, name, _slots(runs, now, th))
        alerts += _incidents(AlertKind.REPEATED_FAILURE, name, _failures(runs), th.failure_streak)
        alerts += _incidents(AlertKind.STALE_DATA, name, _staleness(runs, th))
        alerts += _incidents(AlertKind.ROW_COUNT_DROP, name, _drops(runs, th))
    return sorted(alerts, key=lambda a: (a.collector, a.detected_at, a.kind))
