"""Offline end-to-end run: ``make demo``.

Reruns the airport skill study, the resampling study and the descriptive tables on the committed
data, checks that the committed market result still matches its data and code (the market study
itself is not rerun), draws the figures, writes the report and the README results, then compares
a curated set of metrics with the golden file. Each step is timed; the run fails if a check fails
or the total exceeds the three-minute budget. Timings are written to ``build/demo_timings.json``.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

from weather_pm_quant.reporting import golden, market_check
from weather_pm_quant.reporting.figures import write_figures
from weather_pm_quant.reporting.readme import write_results
from weather_pm_quant.reporting.render import write_report
from weather_pm_quant.studies import airport_skill, descriptives, resampling

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports"
DEMO_BUDGET_S = 180.0
Step = tuple[str, Callable[[], object]]


def study_steps(sample_dir: Path, out_dir: Path) -> list[Step]:
    """The three studies that are rerun, writing their results into ``out_dir``."""
    return [
        (
            "airport skill study",
            lambda: airport_skill.run(sample_dir, out_dir / golden.FILES["skill"]),
        ),
        (
            "resampling study",
            lambda: resampling.write(sample_dir, out_dir / golden.FILES["resampling"]),
        ),
        (
            "descriptive tables",
            lambda: descriptives.run(sample_dir, out_dir / golden.FILES["descriptives"]),
        ),
    ]


def _require_current_market_result() -> None:
    problems = market_check.check(ROOT)
    if problems:
        raise SystemExit("market result is out of date: " + "; ".join(problems))


def main() -> int:
    steps: list[Step] = [
        *study_steps(ROOT / "data" / "sample", REPORTS),
        ("market result check", _require_current_market_result),
        ("figures", lambda: write_figures(golden.load_reports(REPORTS), REPORTS / "figures")),
        ("report", write_report),
        ("README results", write_results),
    ]
    timings: dict[str, float] = {}
    t_start = time.perf_counter()
    for name, fn in steps:
        t0 = time.perf_counter()
        fn()
        timings[name] = time.perf_counter() - t0
        print(f"{timings[name]:7.1f} s  {name}", flush=True)
    problems = golden.check(REPORTS)
    total = time.perf_counter() - t_start
    timings["total"] = total
    out = ROOT / "build"
    out.mkdir(exist_ok=True)
    (out / "demo_timings.json").write_text(json.dumps(timings, indent=1) + "\n")
    for p in problems:
        print(f"golden mismatch: {p}", file=sys.stderr)
    print(f"golden check: {'FAILED' if problems else 'ok'}")
    print(f"{total:7.1f} s  total (budget {DEMO_BUDGET_S:.0f} s)")
    return 1 if problems or total > DEMO_BUDGET_S else 0


if __name__ == "__main__":
    raise SystemExit(main())
