"""Render ``reports/REPORT.md`` from ``report_template.md`` and the results files.

Every result in the report is substituted from the JSON files of the studies (placeholders look
like ``<<name>>``), so the text cannot drift from the results. The conclusion of the market test
is read from the analysis plan, word for word, from the row that applies.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

from weather_pm_quant.reporting import golden
from weather_pm_quant.reporting.golden import Results

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports"
PLAN = ROOT / "docs" / "ANALYSIS_PLAN.md"
TEMPLATE = Path(__file__).with_name("report_template.md")
_PLACEHOLDER = re.compile(r"<<([a-z0-9_]+)>>")
# The commit that wrote the market result, as published: filled in here, nowhere else.
RESULT_COMMIT = "8fd8fd1"
RESULT_TEXT = (
    f"The result was written by commit `{RESULT_COMMIT}`, whose source tree has the hash printed "
    "in the plan. Unused code was removed afterwards. The run followed the push of the plan at "
    "once: this shows the order, not a long freeze."
)


def p_text(x: float) -> str:
    """A p-value to three places, floored at ``p < 0.001``."""
    if x >= 1e-3:
        return f"p = {x:.3f}"
    return "p < 0.001"


def fill(text: str, values: dict[str, str]) -> str:
    """``text`` with every ``<<name>>`` replaced; an unknown name is an error."""
    missing = sorted(set(_PLACEHOLDER.findall(text)) - set(values))
    if missing:
        raise KeyError(f"placeholders without a value: {missing}")
    return _PLACEHOLDER.sub(lambda m: values[m[1]], text)


def plan_conclusion(interval: list[float], plan: str) -> tuple[str, str]:
    """``(result, conclusion)``: the row of the plan's table that this interval falls in."""
    low, high = interval
    row = "Interval below zero" if high < 0 else "Interval above zero" if low > 0 else ""
    row = row or "Interval includes zero"
    match = re.search(rf"^\| {row} \| (.+?) \|$", plan, re.MULTILINE)
    if match is None:
        raise ValueError("the analysis plan has no conclusion for this result")
    return row, f"{match[1]}."


def _ci(interval: list[float], digits: int = 3) -> str:
    return f"{interval[0]:.{digits}f} to {interval[1]:.{digits}f}"


def _market_values(res: dict[str, Any], plan: str) -> dict[str, str]:
    test, log, sample = res["primary_test"], res["log_score"], res["sample"]
    rule, kelly = res["five_contract_rule"], res["kelly"]
    row, conclusion = plan_conclusion(test["hac_ci_95"], plan)
    out = {
        "n_dates_market": f"{sample['n_dates']}",
        "n_events": f"{sample['n_events']}",
        "market_first": sample["first_date"],
        "market_last": sample["last_date"],
        "dates_left_out": ", ".join(sample["dates_left_out"]),
        "brier_market": f"{res['brier']['market']:.3f}",
        "brier_emos": f"{res['brier']['emos']:.3f}",
        "brier_clim": f"{res['brier']['climatology']:.3f}",
        "diff": f"{test['mean_diff_emos_minus_market']:+.3f}",
        "diff_abs": f"{abs(test['mean_diff_emos_minus_market']):.3f}",
        "diff_ci": _ci(test["hac_ci_95"]),
        "diff_t": f"{test['statistic']:.2f}",
        "diff_p": p_text(test["p_value"]),
        "diff_lags": f"{test['newey_west_lags']}",
        "diff_boot_ci": _ci(test["secondary_bootstrap_ci_95"]),
        "mdd": f"{test['minimum_detectable_difference']:.3f}",
        "mdd_power": f"{test['assumed_power_of_minimum_detectable_difference']:.0%}",
        "log_floor": f"{log['floor']:g}",
        "log_market": f"{log['market']:.3f}",
        "log_emos": f"{log['emos']:.3f}",
        "log_clim": f"{log['climatology']:.3f}",
        "log_diff": f"{log['emos_minus_market']:+.3f}",
        "log_ci": _ci(log["bootstrap_ci_95"]),
        "plan_row": row,
        "plan_conclusion": conclusion,
        "result_text": RESULT_TEXT,
        "plan_commit": res["analysis_plan_commit"][:7],
        "overround": f"{res['mean_overround']:.3f}",
        "rule_contracts": f"{rule['contracts']:g}",
        "rule_entries": f"{rule['entries']:,}",
        "rule_wins": f"{rule['wins']}",
        "rule_empty": f"{rule['empty_dates']}",
        "rule_hit": f"{rule['hit_rate']:.4f}",
        "rule_ask": f"{rule['ask']:.4f}",
        "rule_fee": f"{rule['fee']:.4f}",
        "rule_gap": f"{rule['gap']:.4f}",
        "rule_ci": _ci(rule["gap_ci_95"], 4),
        "kelly_fraction": f"{kelly['fraction']:g}",
        "kelly_joint": f"{kelly['mean_stake_share_joint']:.1%}",
        "kelly_separate": f"{kelly['mean_stake_share_separate']:.1%}",
        "kelly_pos_joint": f"{kelly['mean_positions_joint']:.1f}",
        "kelly_pos_separate": f"{kelly['mean_positions_separate']:.1f}",
    }
    cost = [
        "| Spent on one bucket | Books that fill within 10 levels | Above best ask, books filled "
        "| Above best ask, same books at every stake |",
        "|---|---|---|---|",
    ]
    for r in res["execution_cost"]:
        cost.append(
            f"| ${r['stake']:,.0f} | {r['share_filled']:.1%} | {r['mean_slippage']:.4f} "
            f"| {r['mean_slippage_same_books']:.4f} |"
        )
    out["cost_table"] = "\n".join(cost)
    out["n_books"] = f"{res['execution_cost'][0]['n_books']:,}"
    first, *_, last = res["execution_cost"]
    out["fill_small_stake"] = f"${first['stake']:,.0f}"
    out["fill_small"] = f"{first['share_filled']:.0%}"
    out["fill_big_stake"] = f"${last['stake']:,.0f}"
    out["fill_big"] = f"{last['share_filled']:.1%}"
    stale = res["stale_quotes"]
    out["stale_first_hours"] = f"{stale[0]['hours_old']}"
    out["stale_first"] = f"{stale[0]['mean_abs_mid_error']:.4f}"
    out["stale_last_hours"] = f"{stale[-1]['hours_old']}"
    out["stale_last"] = f"{stale[-1]['mean_abs_mid_error']:.4f}"
    rows = ["| Quote age (hours) | Quotes | Mid error | Ask error |", "|---|---|---|---|"]
    for r in stale:
        rows.append(
            f"| {r['hours_old']} | {r['n']:,} | {r['mean_abs_mid_error']:.4f} "
            f"| {r['mean_abs_ask_error']:.4f} |"
        )
    out["stale_table"] = "\n".join(rows)
    return out


def _skill_values(res: dict[str, Any]) -> dict[str, str]:
    honest, leaky = res["honest"], res["look_ahead"]
    crps, dm, sample = honest["pooled_standardised_crps"], honest["dm_test"], honest["sample"]
    false = res["false_skill_from_look_ahead"]
    return {
        "crps_clim": f"{crps['climatology']:.3f}",
        "crps_raw": f"{crps['raw_nwp']:.3f}",
        "crps_emos": f"{crps['emos']:.3f}",
        "leak_crps_raw": f"{leaky['pooled_standardised_crps']['raw_nwp']:.3f}",
        "leak_crps_emos": f"{leaky['pooled_standardised_crps']['emos']:.3f}",
        "false_raw": f"{false['raw_nwp']:.1%}",
        "false_emos": f"{false['emos']:.1%}",
        "crpss_raw": f"{honest['crpss']['emos_vs_raw_nwp']:.1%}",
        "crpss_clim": f"{honest['crpss']['emos_vs_climatology']:.1%}",
        "dm_stat": f"{dm['statistic']:.2f}",
        "dm_p": p_text(dm["p_value"]),
        "dm_diff": f"{dm['mean_diff_emos_minus_raw']:.3f}",
        "dm_ci": _ci(dm["hac_ci_95_mean_diff"]),
        "dm_boot_ci": _ci(dm["bootstrap_ci_95_mean_diff"]),
        "dm_lags": f"{dm['newey_west_lags']}",
        "long_lags": f"{res['added_after_the_fact']['newey_west_lags']}",
        "long_ci": _ci(res["added_after_the_fact"]["hac_ci_95_mean_diff"]),
        "n_dates_skill": f"{sample['n_scored_dates']:,}",
        "n_city_days": f"{sample['n_city_days']:,}",
        "skill_first": sample["first_scored_date"],
        "skill_last": sample["last_scored_date"],
    }


def _resampling_values(res: dict[str, Any]) -> dict[str, str]:
    placebo, weeks, power = res["placebo"], res["weeks"], res["power"]
    weekday, sample = res["weekday"], res["sample"]
    out = {
        "rs_first": sample["first_date"],
        "rs_last": sample["last_date"],
        "rs_city_days": f"{sample['n_city_days']:,}",
        "rs_dates": f"{placebo['n_dates']:,}",
        "rs_rows": f"{placebo['n_rows']:,}",
        "rs_weeks": f"{weeks['n_weeks']}",
        "rs_sims": f"{placebo['n_sim']}",
        "rs_perms": f"{placebo['n_perm']}",
    }
    for key, cell in (
        ("fpr_rows", placebo["entry_shuffle"]),
        ("fpr_dates", placebo["date_shuffle"]),
        ("fpr_week_dates", weeks["date_shuffle"]),
        ("fpr_weeks", weeks["week_shuffle"]),
    ):
        out[key] = f"{cell['rate']:.1%}"
        out[f"{key}_ci"] = f"{cell['ci'][0]:.1%} to {cell['ci'][1]:.1%}"
    rows = [
        "| Consecutive dates | Share of blocks that reject | Blocks | Non-overlapping blocks |",
        "|---|---|---|---|",
    ]
    for length, share, n, separate in zip(
        power["lengths"],
        power["share_rejecting"],
        power["n_blocks"],
        power["n_non_overlapping"],
        strict=True,
    ):
        rows.append(f"| {length} | {share:.0%} | {n} | {separate} |")
    out["power_table"] = "\n".join(rows)
    out["power_short"] = f"{power['share_rejecting'][0]:.0%}"
    out["power_short_n"] = f"{power['lengths'][0]}"
    out["power_long"] = f"{power['share_rejecting'][-1]:.0%}"
    out["power_long_n"] = f"{power['lengths'][-1]}"
    for key in ("n_tests", "n_raw", "n_bh", "n_holm"):
        out[f"wd_{key}"] = f"{weekday[key]}"
    table = [
        "| City | Weekday | Error minus other days (C) | p | BH | Holm |",
        "|---|---|---|---|---|---|",
    ]
    for t in weekday["tests"]:
        table.append(
            f"| {t['city']} | {t['weekday']} | {t['diff_c']:+.2f} | {t['p_value']:.3f} "
            f"| {'reject' if t['rejected_bh'] else '-'} "
            f"| {'reject' if t['rejected_holm'] else '-'} |"
        )
    out["wd_table"] = "\n".join(table)
    return out


def _descriptive_values(res: dict[str, Any]) -> dict[str, str]:
    devig, delay = res["devig"], res["gfs_delay"]
    return {
        "devig_table": "\n".join(
            [
                "| Events | Buckets | Mean sum of mids minus one | Mean absolute difference "
                "| Largest difference |",
                "|---|---|---|---|---|",
                f"| {devig['n_events']} | {devig['n_buckets']:,} | {devig['mean_overround']:.4f} "
                f"| {devig['mean_abs_diff']:.4f} | {devig['max_abs_diff']:.4f} |",
            ]
        ),
        "delay_table": "\n".join(
            [
                "| Cycles | Median delay (h) | 95th percentile (h) | Largest (h) "
                f"| Over the assumed {delay['assumed_hours']:g} h |",
                "|---|---|---|---|---|",
                f"| {delay['n_cycles']:,} | {delay['median_hours']:.2f} "
                f"| {delay['p95_hours']:.2f} | {delay['max_hours']:.2f} "
                f"| {delay['n_over_assumed']} |",
            ]
        ),
    }


def values(results: Results, plan: str | None = None) -> dict[str, str]:
    """Placeholder name to display string."""
    plan = PLAN.read_text() if plan is None else plan
    return {
        **_market_values(results["market"], plan),
        **_skill_values(results["skill"]),
        **_resampling_values(results["resampling"]),
        **_descriptive_values(results["descriptives"]),
    }


def render(results: Results, template: str | None = None) -> str:
    """The report text for the given results."""
    return fill(TEMPLATE.read_text() if template is None else template, values(results))


def write_report(reports: Path = REPORTS) -> Path:
    path = reports / "REPORT.md"
    path.write_text(render(golden.load_reports(reports)))
    return path


if __name__ == "__main__":
    print(write_report(Path(sys.argv[1]) if len(sys.argv) > 1 else REPORTS))
