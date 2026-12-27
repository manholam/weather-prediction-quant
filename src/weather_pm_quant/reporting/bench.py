"""Wall-clock time of each study step of ``make demo`` against its budget.

``python -m weather_pm_quant.reporting.bench`` runs the steps into a temporary folder, so no
committed file changes, and exits non-zero if a step or the total is over budget.
"""

from __future__ import annotations

import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from weather_pm_quant.reporting.demo import DEMO_BUDGET_S, ROOT, Step, study_steps

STEP_BUDGET_S = 90.0


def time_steps(steps: Sequence[Step]) -> list[tuple[str, float]]:
    timings = []
    for name, fn in steps:
        start = time.perf_counter()
        fn()
        timings.append((name, time.perf_counter() - start))
    return timings


def over_budget(timings: Sequence[tuple[str, float]]) -> list[str]:
    """The steps over their budget, and ``"total"`` if the sum is over the demo's."""
    slow = [name for name, seconds in timings if seconds > STEP_BUDGET_S]
    return slow + (["total"] if sum(s for _, s in timings) > DEMO_BUDGET_S else [])


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        timings = time_steps(study_steps(ROOT / "data" / "sample", Path(tmp)))
    for name, seconds in timings:
        print(f"{seconds:7.2f} s  {name}")
    slow = over_budget(timings)
    if slow:
        print(f"over budget: {slow}", file=sys.stderr)
    return 1 if slow else 0


if __name__ == "__main__":
    raise SystemExit(main())
