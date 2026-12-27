"""The planted look-ahead check: its parts, and one real run."""

from __future__ import annotations

import hashlib
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
planted = importlib.import_module("planted_lookahead")

PASS = dict.fromkeys(planted.TESTS, "passed")
FAIL = dict.fromkeys(planted.TESTS, "failed")


def test_plant_replaces_a_single_match() -> None:
    assert planted.plant("a\nb\n", "b\n", "c\nb\n") == "a\nc\nb\n"


@pytest.mark.parametrize("text", ["a\n", "b\nb\n"])
def test_plant_refuses_zero_or_two_matches(text: str) -> None:
    with pytest.raises(planted.PlantError, match="exactly once"):
        planted.plant(text, "b\n", "c\n")


def test_only_an_assertion_counts_as_a_failed_test() -> None:
    xml = """<testsuites><testsuite>
      <testcase name="ok"/>
      <testcase name="caught"><failure message="AssertionError: differs"/></testcase>
      <testcase name="bare"><failure message="assert 1 == 2"/></testcase>
      <testcase name="crash"><failure message="TypeError: bad column"/></testcase>
      <testcase name="setup"><error message="fixture"/></testcase>
      <testcase name="skip"><skipped message="no"/></testcase>
    </testsuite></testsuites>"""
    assert planted.parse_outcomes(xml) == {
        "ok": "passed",
        "caught": "failed",
        "bare": "failed",
        "crash": "error",
        "setup": "error",
        "skip": "error",
    }


def test_success_needs_every_test_to_pass_clean_and_fail_planted() -> None:
    first = planted.TESTS[0]
    assert planted.problems(PASS, FAIL) == []
    assert len(planted.problems(PASS, PASS)) == len(planted.TESTS)
    assert planted.problems(PASS, {**FAIL, first: "passed"}) == [
        f"{first}: passed on the planted copy, expected failed"
    ]
    assert planted.problems(PASS, {**FAIL, first: "error"})
    assert planted.problems({**PASS, first: "failed"}, FAIL)
    assert planted.problems({}, {})


def _digest() -> dict[str, str]:
    names = subprocess.run(
        ["git", "ls-files", "src", "tests"], cwd=REPO, check=True, capture_output=True, text=True
    ).stdout.splitlines()
    return {n: hashlib.sha256((REPO / n).read_bytes()).hexdigest() for n in names}


def test_the_bug_is_caught_and_the_working_tree_is_untouched(
    capsys: pytest.CaptureFixture[str],
) -> None:
    before = _digest()
    code = planted.main()
    assert code == 0, capsys.readouterr().err
    assert _digest() == before


def test_a_moved_anchor_is_reported_as_not_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(planted, "ANCHOR", "no such line\n")
    assert planted.main() == 2
    assert "exactly once, found 0" in capsys.readouterr().err
