"""Plant a look-ahead bug in a temporary copy of the repo and check that the tests catch it.

One line of the skill study is replaced so that its as-of reads use a time far in the future
instead of the decision time, which makes them ignore ``known_at_utc``. The tests that inject a
row published after the decision time must pass on the clean copy and fail on the planted one.

This proves that these tests catch this bug. It says nothing about whether an AI audit would.

The working tree is only read: every tracked file is copied to a temporary folder, and both the
replacement and the test runs happen there. Exit code 0 means the bug was caught.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TARGET = "src/weather_pm_quant/forecast/skill.py"
ANCHOR = "    lo, hi = -(gap + window), -(1 + gap)\n"
PLANTED = (
    '    targets = targets.assign(decision_time=pd.Timestamp("2100-01-01", tz="UTC"))\n' + ANCHOR
)
TEST_CLASS = "tests/test_forecast.py::TestAsOfReads"
TESTS = (
    "test_injected_future_forecast_revision_is_invisible",
    "test_injected_future_observation_revision_is_invisible",
)


class PlantError(RuntimeError):
    """The check could not be carried out, so it says nothing about the tests."""


def plant(text: str, anchor: str, replacement: str) -> str:
    """Replace ``anchor``, which must occur exactly once in ``text``."""
    count = text.count(anchor)
    if count != 1:
        raise PlantError(f"the anchor must match exactly once, found {count}: {anchor.strip()!r}")
    return text.replace(anchor, replacement)


def copy_tracked(repo: Path, dest: Path) -> None:
    """Copy the tracked files of ``repo``, as they are on disk, to ``dest``."""
    listing = subprocess.run(
        ["git", "ls-files", "-z"], cwd=repo, check=True, capture_output=True, text=True
    )
    for name in filter(None, listing.stdout.split("\0")):
        source = repo / name
        if source.is_file():
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest / name)


def parse_outcomes(junit_xml: str) -> dict[str, str]:
    """Map each test name to ``passed``, ``failed`` (an assertion) or ``error`` (anything else)."""
    outcomes = {}
    for case in ET.fromstring(junit_xml).iter("testcase"):
        failure = case.find("failure")
        if failure is not None:
            asserted = failure.get("message", "").startswith(("AssertionError", "assert "))
            outcome = "failed" if asserted else "error"
        elif case.find("error") is not None or case.find("skipped") is not None:
            outcome = "error"
        else:
            outcome = "passed"
        outcomes[case.get("name", "")] = outcome
    return outcomes


def run_tests(copy: Path) -> dict[str, str]:
    """Run the injected-row tests in ``copy``, against the package in ``copy``."""
    env = {
        k: v for k, v in os.environ.items() if not k.startswith(("COV_", "COVERAGE_", "PYTEST_"))
    }
    env["PYTHONPATH"] = str(copy / "src")
    where = subprocess.run(
        [sys.executable, "-c", "import weather_pm_quant as w; print(w.__file__)"],
        cwd=copy, env=env, check=True, capture_output=True, text=True,
    )  # fmt: skip
    if not Path(where.stdout.strip()).resolve().is_relative_to(copy.resolve()):
        raise PlantError(f"the tests would import {where.stdout.strip()}, not the copy")
    report = copy / "junit.xml"
    report.unlink(missing_ok=True)
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    command += [f"--junitxml={report}", *(f"{TEST_CLASS}::{name}" for name in TESTS)]
    result = subprocess.run(command, cwd=copy, env=env, capture_output=True, text=True)
    if result.returncode not in (0, 1) or not report.is_file():
        raise PlantError(f"pytest did not run the tests:\n{result.stdout}{result.stderr}")
    return parse_outcomes(report.read_text(encoding="utf-8"))


def problems(clean: Mapping[str, str], planted: Mapping[str, str]) -> list[str]:
    """Why the check fails; empty if every test passes clean and fails with the bug."""
    found = []
    for name in TESTS:
        for label, got, want in (
            ("clean copy", clean.get(name, "missing"), "passed"),
            ("planted copy", planted.get(name, "missing"), "failed"),
        ):
            if got != want:
                found.append(f"{name}: {got} on the {label}, expected {want}")
    return found


def main() -> int:
    try:
        with tempfile.TemporaryDirectory(prefix="planted-lookahead-") as tmp:
            copy = Path(tmp)
            copy_tracked(REPO, copy)
            target = copy / TARGET
            planted_text = plant(target.read_text(encoding="utf-8"), ANCHOR, PLANTED)
            clean = run_tests(copy)
            target.write_text(planted_text, encoding="utf-8")
            planted = run_tests(copy)
    except (PlantError, OSError, subprocess.CalledProcessError) as exc:
        print(f"planted look-ahead: could not run: {exc}", file=sys.stderr)
        return 2
    found = problems(clean, planted)
    for line in found:
        print(f"planted look-ahead: {line}", file=sys.stderr)
    if not found:
        print(f"planted look-ahead: caught by {len(TESTS)} tests that pass on the clean copy")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
