"""A small curated subset of headline metrics, checked against a golden file with tolerances.

``reports/golden_metrics.json`` holds, for each metric, the reference value and its own absolute
tolerance. The check compares metrics of the studies that ``make demo`` reruns with the golden
values; it is not a hash of the output files. The market result is not rerun and has its own
check (``reporting.market_check``).

``python -m weather_pm_quant.reporting.golden write`` regenerates the golden file from the current
reports; ``... check`` (the default) exits non-zero on any deviation.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports"
FILES = {
    "skill": "airport_skill.json",
    "resampling": "resampling.json",
    "market": "market_comparison.json",
    "descriptives": "descriptives.json",
}

Path_ = tuple[str | int, ...]
Results = dict[str, dict[str, Any]]


@dataclass(frozen=True)
class MetricSpec:
    """One metric: where it lives in a results file and how closely it must match."""

    name: str
    source: str  # a key of ``FILES``
    path: Path_
    atol: float


def specs() -> list[MetricSpec]:
    """The curated metric list."""
    out = []
    for model in ("climatology", "raw_nwp", "emos"):
        out.append(
            MetricSpec(
                f"skill.crps.{model}",
                "skill",
                ("honest", "pooled_standardised_crps", model),
                1e-3,
            )
        )
    for model in ("raw_nwp", "emos"):
        out.append(
            MetricSpec(
                f"skill.look_ahead.{model}",
                "skill",
                ("false_skill_from_look_ahead", model),
                2e-3,
            )
        )
    dm: Path_ = ("honest", "dm_test")
    out += [
        MetricSpec("skill.dm.mean_diff", "skill", (*dm, "mean_diff_emos_minus_raw"), 1e-3),
        MetricSpec("skill.dm.ci_low", "skill", (*dm, "hac_ci_95_mean_diff", 0), 2e-3),
        MetricSpec("skill.dm.ci_high", "skill", (*dm, "hac_ci_95_mean_diff", 1), 2e-3),
    ]
    for part, name in (
        ("placebo", "entry_shuffle"),
        ("placebo", "date_shuffle"),
        ("weeks", "date_shuffle"),
        ("weeks", "week_shuffle"),
    ):
        out.append(
            MetricSpec(f"resampling.{part}.{name}", "resampling", (part, name, "rate"), 0.01)
        )
    for i in range(4):
        out.append(
            MetricSpec(f"resampling.power.{i}", "resampling", ("power", "share_rejecting", i), 0.01)
        )
    for key in ("n_raw", "n_bh", "n_holm"):
        out.append(MetricSpec(f"resampling.weekday.{key}", "resampling", ("weekday", key), 0.0))
    out.append(
        MetricSpec(
            "descriptives.devig.mean_abs_diff", "descriptives", ("devig", "mean_abs_diff"), 1e-6
        )
    )
    return out


def _lookup(node: Any, path: Path_) -> float:
    for key in path:
        node = node[key]
    return float(node)


def extract_metrics(results: Results) -> dict[str, float]:
    """The curated metrics, by name."""
    return {s.name: _lookup(results[s.source], s.path) for s in specs()}


def build_golden(results: Results) -> dict[str, Any]:
    """Golden-file content: value and tolerance for every curated metric."""
    values = extract_metrics(results)
    return {
        "note": "curated headline metrics; pass when |actual - value| <= atol",
        "metrics": {s.name: {"value": round(values[s.name], 6), "atol": s.atol} for s in specs()},
    }


def compare(actual: dict[str, float], golden: dict[str, Any]) -> list[str]:
    """Human-readable deviations of ``actual`` from ``golden`` (empty when everything passes)."""
    problems: list[str] = []
    ref = golden["metrics"]
    for name in sorted(set(ref) | set(actual)):
        if name not in actual:
            problems.append(f"{name}: missing from the results")
        elif name not in ref:
            problems.append(f"{name}: missing from the golden file")
        else:
            g = ref[name]
            if not abs(actual[name] - g["value"]) <= g["atol"]:
                problems.append(
                    f"{name}: {actual[name]:.6g} vs golden {g['value']:.6g} (tol {g['atol']:.3g})"
                )
    return problems


def load_reports(reports: Path = REPORTS) -> Results:
    """The results files as dictionaries."""
    return {key: json.loads((reports / name).read_text()) for key, name in FILES.items()}


def check(reports: Path = REPORTS) -> list[str]:
    """Compare the results under ``reports`` with ``reports/golden_metrics.json``."""
    golden = json.loads((reports / "golden_metrics.json").read_text())
    return compare(extract_metrics(load_reports(reports)), golden)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    mode = args[0] if args else "check"
    if mode == "write":
        path = REPORTS / "golden_metrics.json"
        path.write_text(json.dumps(build_golden(load_reports()), indent=1) + "\n")
        print(f"wrote {path}")
        return 0
    problems = check()
    for p in problems:
        print(f"golden mismatch: {p}", file=sys.stderr)
    print(f"golden check: {'FAILED' if problems else 'ok'} ({len(specs())} metrics)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
