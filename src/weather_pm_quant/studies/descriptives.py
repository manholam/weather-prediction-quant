"""Two small descriptive tables on committed public data. No forecast, outcome or test.

* How far the two ways of removing the margin differ on the decision books: the absolute
  difference between the multiplicative and the power probability of each bucket, from the mid
  prices of every event with a complete book. Neither is judged.
* How long after its cycle time a GFS file appeared in NOAA's public bucket. A LOWER BOUND on
  when a user could have had a forecast (see ``docs/sources.md``).

``python -m weather_pm_quant.studies.descriptives``
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from weather_pm_quant.ingest.airports import GFS_TIMES_FILE
from weather_pm_quant.ingest.market_slice import (
    BUCKET_KEYS,
    EVENT_KEYS,
    SLICE_DIR,
    MarketSlice,
    load_market_slice,
)
from weather_pm_quant.ingest.openmeteo import PUBLICATION_LAG
from weather_pm_quant.markets import devig_multiplicative, devig_power, mids, overround

REPO_ROOT = Path(__file__).resolve().parents[3]
ASSUMED_LAG_HOURS = PUBLICATION_LAG.total_seconds() / 3600.0


def devig_gap(data: MarketSlice) -> dict[str, Any]:
    """Absolute difference between the two de-vig probabilities, pooled over buckets."""
    complete = data.events.loc[data.events["complete_book"], BUCKET_KEYS]
    top = data.books.loc[data.books["level"] == 0, [*BUCKET_KEYS, "bid_price", "ask_price"]]
    table = complete.merge(top, on=BUCKET_KEYS, validate="one_to_one").sort_values(BUCKET_KEYS)
    gaps, margins = [], []
    for _, event in table.groupby(EVENT_KEYS, sort=False):
        prices = mids(event["bid_price"], event["ask_price"])
        gaps.append(np.abs(devig_multiplicative(prices) - devig_power(prices)))
        margins.append(overround(event["bid_price"], event["ask_price"]))
    all_gaps = np.concatenate(gaps)
    return {
        "n_events": len(gaps),
        "n_buckets": int(all_gaps.size),
        "mean_overround": float(np.mean(margins)),
        "mean_abs_diff": float(all_gaps.mean()),
        "max_abs_diff": float(all_gaps.max()),
    }


def publication_delay(times: pd.DataFrame) -> dict[str, Any]:
    """Hours from GFS cycle time to the file's last-modified time, over all cycles."""
    hours = (times["last_modified_utc"] - times["cycle_time_utc"]).dt.total_seconds() / 3600.0
    return {
        "n_cycles": int(hours.size),
        "median_hours": float(hours.median()),
        "p95_hours": float(hours.quantile(0.95)),
        "max_hours": float(hours.max()),
        "assumed_hours": ASSUMED_LAG_HOURS,
        "n_over_assumed": int((hours > ASSUMED_LAG_HOURS).sum()),
    }


def run(sample_dir: Path, out_path: Path) -> None:
    """Both tables from the committed sample, written as JSON."""
    result = {
        "devig": devig_gap(load_market_slice(sample_dir / SLICE_DIR)),
        "gfs_delay": publication_delay(pd.read_parquet(sample_dir / GFS_TIMES_FILE)),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Descriptive tables on the committed data.")
    ap.add_argument("--sample-dir", type=Path, default=REPO_ROOT / "data" / "sample")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "reports" / "descriptives.json")
    args = ap.parse_args(argv)
    run(args.sample_dir, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
