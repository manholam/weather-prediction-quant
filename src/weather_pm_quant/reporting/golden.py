"""A small curated subset of headline metrics, checked against a golden file with tolerances.

``reports/golden_metrics.json`` holds, for each metric, the reference value and its own absolute
and relative tolerance (Monte Carlo quantities get wider bands than closed-form ones). The check
compares metrics extracted from ``forecast_skill.json``, ``backtest.json`` and
``companion.json`` with the golden values; it is not a hash of the output files.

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
GOLDEN_PATH = REPORTS / "golden_metrics.json"

Path_ = tuple[str | int, ...]


@dataclass(frozen=True)
class MetricSpec:
    """One metric: where it lives in a results file and how closely it must match."""

    name: str
    source: str  # "skill", "backtest" or "companion"
    path: Path_
    atol: float
    rtol: float = 0.0


def specs() -> list[MetricSpec]:
    """The curated metric list."""
    out = [
        MetricSpec(f"skill.crps.{m}", "skill", ("pooled_standardised_crps", m), 1e-3)
        for m in ("climatology", "raw_nwp", "emos")
    ]
    out += [
        MetricSpec(f"skill.crpss.{m}", "skill", ("crpss", f"emos_vs_{m}"), 2e-3)
        for m in ("raw_nwp", "climatology")
    ]
    out += [
        MetricSpec("skill.dm.statistic", "skill", ("dm_test", "statistic"), 0.05),
        MetricSpec("skill.dm.mean_diff", "skill", ("dm_test", "mean_diff_emos_minus_raw"), 1e-3),
        MetricSpec("skill.dm.ci_low", "skill", ("dm_test", "hac_ci_95_mean_diff", 0), 2e-3),
        MetricSpec("skill.dm.ci_high", "skill", ("dm_test", "hac_ci_95_mean_diff", 1), 2e-3),
    ]
    for edge in ("null", "planted"):
        for mode in ("leaky", "guarded"):
            for fill in ("cross", "mid"):
                base: Path_ = ("leak_vs_guard", edge, mode, fill)
                tag = f"backtest.{edge}.{mode}.{fill}"
                out.append(
                    MetricSpec(
                        f"{tag}.mean_daily_pnl", "backtest", (*base, "mean_daily_pnl"), 0.1, 0.02
                    )
                )
                out.append(MetricSpec(f"{tag}.n_fills", "backtest", (*base, "n_fills"), 5.0, 0.02))
    for edge in ("null", "planted"):
        out.append(
            MetricSpec(
                f"backtest.recovery.{edge}.from_outcomes",
                "backtest",
                ("recovery", edge, "estimate_from_outcomes"),
                0.02,
            )
        )
        out.append(
            MetricSpec(
                f"backtest.recovery.{edge}.from_books",
                "backtest",
                ("recovery", edge, "estimate_from_books"),
                0.005,
            )
        )
    out.append(MetricSpec("backtest.null_fpr.rate", "backtest", ("null_fpr", "rate"), 0.01))
    for i in range(4):
        out.append(
            MetricSpec(
                f"backtest.power.days_to_80.{i}",
                "backtest",
                ("power_curve", "days_to_target", i),
                10.0,
            )
        )
        out.append(
            MetricSpec(
                f"backtest.power.analytic_days.{i}",
                "backtest",
                ("power_curve", "analytic_days", i),
                0.5,
            )
        )
        out.append(
            MetricSpec(
                f"backtest.power.exact_days.{i}",
                "backtest",
                ("power_curve", "exact_days", i),
                0.5,
            )
        )
    for key, atol in (
        ("hurdle", 1e-9),
        ("fwer_analytic", 1e-6),
        ("fwer_empirical", 0.02),
        ("null_pass_raw_mean", 1.5),
        ("null_pass_final_mean", 0.2),
        ("planted_kept_final_mean", 1.0),
    ):
        out.append(
            MetricSpec(f"companion.multiplicity.{key}", "companion", ("multiplicity", key), atol)
        )
    for panel, key, atol in (
        ("planted", "delta_bs", 2e-3),
        ("planted", "bss_mkt", 0.02),
        ("planted", "slope_raw", 0.05),
        ("planted", "slope_recal", 0.05),
        ("planted", "slope_market", 0.05),
        ("planted", "gain_vs_market_recal", 2e-3),
        ("null", "gain_vs_market_recal", 2e-3),
    ):
        out.append(
            MetricSpec(
                f"companion.market_skill.{panel}.{key}",
                "companion",
                ("market_skill", panel, key),
                atol,
            )
        )
    for tail, atol in (
        (("planted", "gap"), 0.01),
        (("planted", "expected_gap"), 0.01),
        (("planted", "mean_return"), 0.02),
        (("planted", "jensen_term"), 0.01),
        (("planted", "cov_term"), 0.01),
        (("null", "gap"), 0.01),
        (("sample_size_example",), 1.0),
    ):
        name = ".".join(("companion.edge_identity", *tail))
        out.append(MetricSpec(name, "companion", ("edge_identity", *tail), atol))
    for scenario in ("forecast_edge", "price_edge"):
        for key in ("strategy_gap", "favourite_gap", "matched_gap", "diff_matched"):
            name = f"companion.control.{scenario}.{key}"
            out.append(MetricSpec(name, "companion", ("control", scenario, key), 0.01))
    for key, atol in (("s_star", 15.0), ("s_star_true", 5.0), ("s0_true", 5.0), ("s_lb", 15.0)):
        out.append(MetricSpec(f"companion.sizing.{key}", "companion", ("sizing", key), atol))
    for key in ("gap_uncapped", "gap_capped", "gap_executable", "gap_oracle", "phantom_uncapped"):
        out.append(MetricSpec(f"companion.stale.{key}", "companion", ("stale", key), 0.01))
    out.append(
        MetricSpec(
            "companion.stale.n_stale_selected", "companion", ("stale", "n_stale_selected"), 5.0
        )
    )
    return out


def _lookup(node: Any, path: Path_) -> float:
    for key in path:
        node = node[key]
    return float(node)


def extract_metrics(
    skill: dict[str, Any], backtest: dict[str, Any], companion: dict[str, Any]
) -> dict[str, float]:
    """The curated metrics, by name, from the three results dictionaries."""
    sources = {"skill": skill, "backtest": backtest, "companion": companion}
    return {s.name: _lookup(sources[s.source], s.path) for s in specs()}


def build_golden(
    skill: dict[str, Any], backtest: dict[str, Any], companion: dict[str, Any]
) -> dict[str, Any]:
    """Golden-file content: value and tolerances for every curated metric."""
    values = extract_metrics(skill, backtest, companion)
    return {
        "note": "curated headline metrics; pass when |actual - value| <= atol + rtol * |value|",
        "metrics": {
            s.name: {"value": round(values[s.name], 6), "atol": s.atol, "rtol": s.rtol}
            for s in specs()
        },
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
            tol = g["atol"] + g["rtol"] * abs(g["value"])
            if not abs(actual[name] - g["value"]) <= tol:
                problems.append(
                    f"{name}: {actual[name]:.6g} vs golden {g['value']:.6g} (tol {tol:.3g})"
                )
    return problems


def load_reports(
    reports: Path = REPORTS,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The three results files as dictionaries."""
    skill = json.loads((reports / "forecast_skill.json").read_text())
    backtest = json.loads((reports / "backtest.json").read_text())
    companion = json.loads((reports / "companion.json").read_text())
    return skill, backtest, companion


def check(reports: Path = REPORTS) -> list[str]:
    """Compare the results under ``reports`` with ``reports/golden_metrics.json``."""
    golden = json.loads((reports / "golden_metrics.json").read_text())
    return compare(extract_metrics(*load_reports(reports)), golden)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    mode = args[0] if args else "check"
    if mode == "write":
        GOLDEN_PATH.write_text(json.dumps(build_golden(*load_reports()), indent=1) + "\n")
        print(f"wrote {GOLDEN_PATH}")
        return 0
    problems = check()
    for p in problems:
        print(f"golden mismatch: {p}", file=sys.stderr)
    print(f"golden check: {'FAILED' if problems else 'ok'} ({len(specs())} metrics)")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
