"""Check, without rerunning the market study, that its committed result is still current.

``reports/market_comparison.json`` was written once from the analysis plan. This check reads it
and fails if what it covers has changed since. It covers the input files, the forecasts and the two
study modules; the shared scoring and execution code is covered by unit tests only.

* every input file must have the SHA-256 recorded in the result;
* the two study modules must have the SHA-256 listed in the analysis plan;
* ``reports/market_forecasts.csv`` must be, byte for byte, the text whose SHA-256 the result
  records for the forecasts;
* the forecasts rebuilt from the committed data must equal that file to within
  ``TOLERANCE_C``. The fit's last digits differ between platforms, so a hash of the rebuilt
  forecasts would not.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from weather_pm_quant.ingest.market_slice import EVENT_KEYS, SLICE_DIR, load_market_slice
from weather_pm_quant.ingest.sample import sha256_file
from weather_pm_quant.studies.public_forecast import public_forecast

TOLERANCE_C = 1e-6
RESULT = "reports/market_comparison.json"
FORECASTS = "reports/market_forecasts.csv"
PLAN = "docs/ANALYSIS_PLAN.md"
STUDY_CODE = (
    "src/weather_pm_quant/studies/market_comparison.py",
    "src/weather_pm_quant/studies/public_forecast.py",
)
_KEYS = ["city", "target_date", "model", "known_at_utc"]


def input_problems(result: dict[str, Any], sample_dir: Path) -> list[str]:
    found = []
    for name, want in result["input_sha256"].items():
        matches = sorted(sample_dir.rglob(name))
        if len(matches) != 1 or sha256_file(matches[0]) != want:
            found.append(f"input {name} differs from the one the market result was made from")
    return found


def code_problems(root: Path) -> list[str]:
    plan = (root / PLAN).read_text()
    found = []
    for path in STUDY_CODE:
        match = re.search(rf"\| `{re.escape(path)}` \| `([0-9a-f]{{64}})` \|", plan)
        if match is None or sha256_file(root / path) != match[1]:
            found.append(f"{path} differs from the hash in the analysis plan")
    return found


def forecast_problems(result: dict[str, Any], rebuilt: pd.DataFrame, recorded: Path) -> list[str]:
    """``rebuilt`` against the recorded forecasts, and those against the result's hash."""
    if hashlib.sha256(recorded.read_bytes()).hexdigest() != result["forecast_frame_sha256"]:
        return [f"{recorded.name} is not the file of forecasts that the market result records"]
    held = pd.read_csv(recorded)
    new = rebuilt.assign(
        target_date=rebuilt["target_date"].astype(str),
        known_at_utc=rebuilt["known_at_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    both = held.merge(new, on=_KEYS, how="outer", suffixes=("_held", "_new"), indicator=True)
    if len(held) != len(new) or not (both["_merge"] == "both").all():
        return ["the rebuilt forecasts cover other events than the recorded ones"]
    moved = [
        column
        for column in ("mean_c", "sd_c")
        if not ((both[f"{column}_held"] - both[f"{column}_new"]).abs() <= TOLERANCE_C).all()
    ]
    return [f"the rebuilt forecasts differ from the recorded ones in {c}" for c in moved]


def check(root: Path) -> list[str]:
    """Every problem with the committed market result under ``root``; empty if it is current."""
    result = json.loads((root / RESULT).read_text())
    sample_dir = root / "data" / "sample"
    events = load_market_slice(sample_dir / SLICE_DIR).events[EVENT_KEYS]
    rebuilt = public_forecast(sample_dir, events)
    return [
        *input_problems(result, sample_dir),
        *code_problems(root),
        *forecast_problems(result, rebuilt, root / FORECASTS),
    ]
