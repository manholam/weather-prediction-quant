"""Generated blocks of ``README.md``: the answer, the result bullets and the static badges.

A block is the text between ``<!-- name:start -->`` and ``<!-- name:end -->``. The answer and
results blocks are filled from the results files (``make demo``); the badges block from a full
test run (``make badges``).

``python -m weather_pm_quant.reporting.readme results`` rewrites the answer and results blocks;
``... badges <n_tests> <coverage_pct>`` and ``... badges-from-run <pytest output> <coverage.json>``
rewrite the badges block.
"""

from __future__ import annotations

import json
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from weather_pm_quant.reporting import golden
from weather_pm_quant.reporting.golden import Results
from weather_pm_quant.reporting.render import fill, values

ROOT = Path(__file__).resolve().parents[3]
README = ROOT / "README.md"
_REPO = "manholam/weather-prediction-quant"
_PASSED = re.compile(r"\b(\d+) passed\b[^\n]* in [\d.]+s")

_PLAN_ROW = re.compile(r"^\| An \[analysis plan published before the result\].*$", re.MULTILINE)
_PLAN_ROW_TEXT = (
    "| An [analysis plan published before the result](https://github.com/"
    f"{_REPO}/commit/17b2238) (self-declared; the push time is the only outside record). "
    "<<result_text>> | [`docs/ANALYSIS_PLAN.md`](docs/ANALYSIS_PLAN.md), "
    "`studies/market_comparison.py` | `tests/test_market_comparison.py`, "
    "`tests/test_market_check.py` |"
)

_ANSWER = """\
**Does a simple public forecast beat real Polymarket prices?** No: over <<n_dates_market>> dates
the calibrated public forecast clearly lost. Its Brier score was worse than the market's by
<<diff_abs>> (95% interval <<diff_ci>>). This much data can tell a gap that size, since, using this
run's standard error, <<n_dates_market>> dates could detect <<mdd>> with <<mdd_power>> power,
but not a much smaller one."""

_RESULTS = """\
- **The market won.** Brier score <<brier_market>> for market prices, <<brier_emos>> for the
  forecast and <<brier_clim>> for climatology, on <<n_events>> events; forecast minus market
  <<diff>> (<<diff_ci>>), <<diff_p>>.
- **The forecast does have skill.** It scores <<crpss_clim>> better than climatology, and
  calibration improves raw GFS by <<crpss_raw>> over <<n_dates_skill>> dates (score difference
  <<dm_diff>>, 95% interval <<dm_ci>>). Losing to the market is not the same as being useless.
- **One leaked input would have looked like skill.** The same-day forecast, which is not available
  in time, cuts the calibrated forecast's error score by <<false_emos>> on the same city-days.
- **Shuffle rows and you find effects that are not there.** On a placebo, a row shuffle rejects in
  <<fpr_rows>> of runs (<<fpr_rows_ci>>) instead of 5%; shuffling dates when weeks were assigned
  rejects in <<fpr_week_dates>> (<<fpr_week_dates_ci>>).
- **A short record can mislead.** The calibration gain shows in <<power_short>> of
  <<power_short_n>>-date blocks and in <<power_long>> of <<power_long_n>>-date blocks (overlapping
  blocks). The gain changes over time, so this is not the power for a fixed effect.
- **Buying is harder than scoring.** <<fill_small>> of books can take a <<fill_small_stake>> order
  within 10 price levels and <<fill_big>> a <<fill_big_stake>> order. A 5-contract rule on the
  forecast's signals had hit rate minus price minus fee of <<rule_gap>>
  (<<rule_ci>>; descriptive)."""


def replace_block(text: str, name: str, block: str) -> str:
    """``text`` with the content between the ``name`` markers replaced by ``block``."""
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    head, found_start, rest = text.partition(start)
    _, found_end, tail = rest.partition(end)
    if not (found_start and found_end):
        raise ValueError(f"markers of block {name!r} not found")
    body = block.strip("\n")
    return f"{head}{start}\n{body}\n{end}{tail}"


def render_badges(n_tests: int, coverage_pct: float) -> str:
    """The badge lines; test count and coverage (rounded down) are static shields."""
    ci = f"https://github.com/{_REPO}/actions/workflows/ci.yml"
    shields = "https://img.shields.io/badge"
    return "\n".join(
        [
            f"[![ci]({ci}/badge.svg)]({ci})",
            "[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)]"
            f"(https://codespaces.new/{_REPO})",
            f"![python 3.12]({shields}/python-3.12-blue)",
            f"![licence MIT]({shields}/licence-MIT-green)",
            f"![tests]({shields}/tests-{n_tests}%20passed-brightgreen)",
            f"![coverage]({shields}/coverage-{int(coverage_pct)}%25-brightgreen)",
        ]
    )


def render_blocks(results: Results, text: str) -> str:
    """``text`` with its answer and results blocks and its plan row filled from ``results``."""
    vals = values(results)
    text = replace_block(text, "answer", fill(_ANSWER, vals))
    text = replace_block(text, "results", fill(_RESULTS, vals))
    row = fill(_PLAN_ROW_TEXT, vals)
    text, found = _PLAN_ROW.subn(lambda _: row, text)
    if found != 1:
        raise ValueError("the README must have one row for the analysis plan")
    return text


def parse_pytest_passed(summary: str) -> int:
    """The passed count from the last pytest summary line in ``summary``."""
    found = _PASSED.findall(summary)
    if not found:
        raise ValueError("no pytest summary line with a passed count")
    return int(found[-1])


def write_results(readme: Path = README, reports: Path = golden.REPORTS) -> Path:
    """Rewrite the answer and results blocks from the committed reports."""
    readme.write_text(render_blocks(golden.load_reports(reports), readme.read_text()))
    return readme


def _write_badges(readme: Path, n_tests: int, coverage_pct: float) -> None:
    block = render_badges(n_tests, coverage_pct)
    readme.write_text(replace_block(readme.read_text(), "badges", block))


def main(argv: Sequence[str], readme: Path = README) -> None:
    match list(argv):
        case ["results"]:
            write_results(readme)
        case ["badges", n_tests, coverage_pct]:
            _write_badges(readme, int(n_tests), float(coverage_pct))
        case ["badges-from-run", output, coverage]:
            n_tests_run = parse_pytest_passed(Path(output).read_text())
            percent = json.loads(Path(coverage).read_text())["totals"]["percent_covered"]
            _write_badges(readme, n_tests_run, float(percent))
        case _:
            raise SystemExit("usage: readme results | badges N PCT | badges-from-run OUT JSON")


if __name__ == "__main__":
    main(sys.argv[1:])
