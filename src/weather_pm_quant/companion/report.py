"""Run the companion demos and write ``companion.json`` plus their figures.

``python -m weather_pm_quant.companion.report [out_dir]`` writes ``companion.json`` and one figure
per registered demo under ``out_dir/figures`` (default ``reports``).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from weather_pm_quant.companion.registry import DEMOS, CompanionSettings, Demo
from weather_pm_quant.jsonsafe import clean_json


def run_companion(
    settings: CompanionSettings | None = None, demos: Sequence[Demo] | None = None
) -> dict[str, Any]:
    """Run every demo and return the JSON-safe results, keyed by demo."""
    s = settings or CompanionSettings()
    chosen = DEMOS if demos is None else demos
    results: dict[str, Any] = {"settings": clean_json(asdict(s))}
    for demo in chosen:
        results[demo.key] = clean_json(demo.run(s))
    return results


def write_companion(
    out_dir: Path | str = "reports",
    settings: CompanionSettings | None = None,
    demos: Sequence[Demo] | None = None,
) -> Path:
    """Run the demos, write ``companion.json`` and the figures under ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    chosen = DEMOS if demos is None else demos
    results = run_companion(settings, chosen)
    path = out / "companion.json"
    path.write_text(json.dumps(results, indent=1) + "\n")
    for demo in chosen:
        demo.plot(results[demo.key], out / "figures" / demo.figure)
    return path


if __name__ == "__main__":
    print(write_companion(sys.argv[1] if len(sys.argv) > 1 else "reports"))
