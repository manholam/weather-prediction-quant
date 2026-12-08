"""Render ``reports/REPORT.md`` from ``report_template.md`` and the three results files.

Every number in the report is substituted from ``forecast_skill.json``, ``backtest.json`` and
``companion.json`` (placeholders look like ``<<name>>``), so the text cannot drift from the results.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

from weather_pm_quant.backtest.fills import TradeConfig

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "reports"
TEMPLATE = Path(__file__).with_name("report_template.md")
_PLACEHOLDER = re.compile(r"<<([a-z0-9_]+)>>")


def _p_text(x: float) -> str:
    """A p-value to one order of magnitude, e.g. ``p < 1e-10`` (three places if >= 0.001)."""
    if x >= 1e-3:
        return f"p = {x:.3f}"
    return f"p < 1e-{min(10, math.ceil(-math.log10(x)) - 1)}"


def _pct(x: float, bankroll: float) -> str:
    """A PnL in contract payout units as a percentage of the daily bankroll."""
    v = 100.0 * x / bankroll
    return f"{v:.2f}" if abs(v) >= 0.1 else f"{v:.3f}"


def _narrower_pct(dm: dict[str, Any]) -> str:
    return f"{100 * (1 - dm['bootstrap_se_mean_diff'] / dm['hac_se_mean_diff']):.0f}"


def values(skill: dict[str, Any], bt: dict[str, Any], comp: dict[str, Any]) -> dict[str, str]:
    """Placeholder name to display string."""
    crps = skill["pooled_standardised_crps"]
    dm = skill["dm_test"]
    smp = skill["sample"]
    out: dict[str, str] = {
        "crps_clim": f"{crps['climatology']:.3f}",
        "crps_raw": f"{crps['raw_nwp']:.3f}",
        "crps_emos": f"{crps['emos']:.3f}",
        "crpss_raw": f"{100 * skill['crpss']['emos_vs_raw_nwp']:.1f}",
        "crpss_clim": f"{100 * skill['crpss']['emos_vs_climatology']:.1f}",
        "dm_stat": f"{dm['statistic']:.2f}",
        "dm_p": _p_text(dm["p_value"]),
        "dm_diff": f"{dm['mean_diff_emos_minus_raw']:.3f}",
        "dm_diff_abs": f"{abs(dm['mean_diff_emos_minus_raw']):.3f}",
        "dm_ci_lo": f"{dm['hac_ci_95_mean_diff'][0]:.3f}",
        "dm_ci_hi": f"{dm['hac_ci_95_mean_diff'][1]:.3f}",
        "dm_boot_lo": f"{dm['bootstrap_ci_95_mean_diff'][0]:.3f}",
        "dm_boot_hi": f"{dm['bootstrap_ci_95_mean_diff'][1]:.3f}",
        "dm_boot_narrower_pct": _narrower_pct(dm),
        "dm_lags": str(dm["newey_west_lags"]),
        "n_boot_skill": f"{dm['bootstrap_replicates']:,}",
        "n_dates": f"{smp['n_scored_dates']:,}",
        "n_city_days": f"{smp['n_city_days']:,}",
        "first_date": smp["first_scored_date"],
        "last_date": smp["last_scored_date"],
    }
    lvg = bt["leak_vs_guard"]
    bankroll = TradeConfig().bankroll
    for edge in ("null", "planted"):
        for mode in ("leaky", "guarded"):
            for fill in ("cross", "mid"):
                cell = lvg[edge][mode][fill]
                key = f"{edge}_{mode}_{fill}"
                out[f"pnl_{key}"] = f"{cell['mean_daily_pnl']:.2f}"
                out[f"pct_{key}"] = _pct(cell["mean_daily_pnl"], bankroll)
                out[f"pct_ci_lo_{key}"] = _pct(cell["mean_ci"][0], bankroll)
                out[f"pct_ci_hi_{key}"] = _pct(cell["mean_ci"][1], bankroll)
                out[f"fills_{key}"] = f"{cell['n_fills']:,}"
                out[f"ci_lo_{key}"] = f"{cell['mean_ci'][0]:.2f}"
                out[f"ci_hi_{key}"] = f"{cell['mean_ci'][1]:.2f}"
                t = cell["t_stat"]
                out[f"t_{key}"] = "undefined" if t is None else f"{t:.1f}"
    s = bt["settings"]
    out["replay_days"] = str(s["replay_days"])
    out["planted_delta"] = f"{s['planted_delta']:g}"
    out["revision_weight"] = f"{s['revision_weight']:g}"
    out["bankroll_note"] = f"{bankroll:g}"
    for edge in ("null", "planted"):
        r = bt["recovery"][edge]
        out[f"rec_{edge}"] = f"{r['estimate_from_outcomes']:.3f}"
        out[f"rec_{edge}_lo"] = f"{r['ci'][0]:.3f}"
        out[f"rec_{edge}_hi"] = f"{r['ci'][1]:.3f}"
        out[f"book_{edge}"] = f"{r['estimate_from_books']:.3f}"
    f = bt["null_fpr"]
    out["fpr_pct"] = f"{100 * f['rate']:.1f}"
    out["fpr_lo"] = f"{100 * f['ci_low']:.1f}"
    out["fpr_hi"] = f"{100 * f['ci_high']:.1f}"
    out["fpr_seeds"] = f"{f['n_seeds']:,}"
    out["fpr_days"] = str(f["n_days"])
    pc = bt["power_curve"]
    out["power_seeds"] = str(pc["n_seeds"])
    rows = [
        "| delta (sigma) | simulated (first crossing) | exact (noncentral t) "
        "| Monte Carlo SE (days) | normal approximation |",
        "|---|---|---|---|---|",
    ]
    for d, mc, ex, se, an in zip(
        pc["deltas"],
        pc["days_to_target"],
        pc["exact_days"],
        pc["days_se"],
        pc["analytic_days"],
        strict=True,
    ):
        rows.append(f"| {d:g} | {mc:.0f} | {ex:.0f} | {se:.0f} | {an:.0f} |")
    out["power_table"] = "\n".join(rows)
    out["power_se_pp"] = f"{100 * pc['power_se']:.1f}"
    for i, d in enumerate(pc["deltas"]):
        out[f"power_mc_{i}"] = f"{pc['days_to_target'][i]:.0f}"
        out[f"power_an_{i}"] = f"{pc['analytic_days'][i]:.0f}"
        out[f"power_ex_{i}"] = f"{pc['exact_days'][i]:.0f}"
        out[f"power_se_{i}"] = f"{pc['days_se'][i]:.0f}"
        out[f"power_gap_{i}"] = f"{pc['exact_days'][i] - pc['days_to_target'][i]:.0f}"
        out[f"power_d_{i}"] = f"{d:g}"
    out.update(_multiplicity_values(comp["multiplicity"]))
    out.update(_market_skill_values(comp["market_skill"]))
    out.update(_edge_identity_values(comp["edge_identity"]))
    out.update(_control_values(comp["control"]))
    out.update(_sizing_values(comp["sizing"]))
    out.update(_stale_values(comp["stale"]))
    return out


def _multiplicity_values(res: dict[str, Any]) -> dict[str, str]:
    """Placeholders of the multiplicity screen (section 6.1)."""
    out = {
        "mult_m": f"{res['m']}",
        "mult_planted": f"{res['n_planted']}",
        "mult_null": f"{res['m'] - res['n_planted']}",
        "mult_reps": f"{res['n_reps']}",
        "mult_max_reps": f"{res['max_null_reps']}",
        "mult_hurdle": f"{res['hurdle']:.2f}",
        "mult_bonf": f"{res['bonferroni_t']:.2f}",
        "mult_fwer": f"{res['fwer_analytic']:.3f}",
        "mult_fwer_emp": f"{res['fwer_empirical']:.3f}",
        "mult_fwer_emp_lo": f"{res['fwer_empirical_ci'][0]:.3f}",
        "mult_fwer_emp_hi": f"{res['fwer_empirical_ci'][1]:.3f}",
        "mult_final_lo": f"{res['fwer_final_ci'][0]:.2f}",
        "mult_final_hi": f"{res['fwer_final_ci'][1]:.2f}",
        "mult_kept_lo": f"{res['planted_kept_final_ci'][0]:.2f}",
        "mult_kept_hi": f"{res['planted_kept_final_ci'][1]:.2f}",
    }
    for i, stage in enumerate(res["stages"]):
        out[f"mult_null_{stage}"] = f"{res['null_pass_mean'][i]:.2f}"
        out[f"mult_planted_{stage}"] = f"{res['planted_pass_mean'][i]:.2f}"
        out[f"mult_fwer_{stage}"] = f"{res['fwer_by_stage'][i]:.2f}"
    return out


def _zero_position(ci: list[float]) -> str:
    """Where an interval lies relative to zero."""
    if ci[0] > 0.0:
        return "lies above zero"
    return "lies below zero" if ci[1] < 0.0 else "includes zero"


def _market_skill_values(res: dict[str, Any]) -> dict[str, str]:
    """Placeholders of the skill-against-the-market demo (section 6.2)."""
    out = {
        "ms_info_sd": f"{res['info_sd_planted']:g}",
        "ms_overconf": f"{res['overconfidence']:g}",
        "ms_purge": f"{res['purge_days']}",
        "ms_refit": f"{res['refit_every_days']}",
        "ms_min_train": f"{res['min_train']}",
        "ms_boot": f"{res['n_boot']:,}",
        "ms_legs": f"{res['n_legs']:,}",
        "ms_scored": f"{res['n_scored']:,}",
        "ms_scored_dates": f"{res['n_scored_dates']:,}",
        "ms_fits": f"{res['n_fits']}",
        "ms_first_refit": f"{res['first_refit_day']}",
    }
    digits = {"delta_bs": 4, "gain_vs_market": 4, "gain_vs_market_recal": 4, "bss_mkt": 3}
    digits |= {"slope_raw": 2, "slope_market": 2, "slope_recal": 2}
    for panel in ("planted", "null"):
        for key, d in digits.items():
            lo, hi = res[panel][f"{key}_ci"]
            out[f"ms_{panel}_{key}"] = f"{res[panel][key]:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"
        for key in ("delta_bs", "gain_vs_market_recal"):
            out[f"ms_{panel}_{key}_zero"] = _zero_position(res[panel][f"{key}_ci"])
    return out


def _interval_position(x: float, ci: list[float]) -> str:
    """Where a value lies relative to an interval."""
    if x < ci[0]:
        return "lies below"
    return "lies above" if x > ci[1] else "lies inside"


def _edge_identity_values(res: dict[str, Any]) -> dict[str, str]:
    """Placeholders of the edge-identity demo (section 6.3)."""
    out = {
        "ei_info_sd": f"{res['info_sd_planted']:g}",
        "ei_min_edge": f"{res['min_edge']:g}",
        "ei_fee_rate": f"{res['fee_rate']:g}",
        "ei_boot": f"{res['n_boot']:,}",
        "ei_pi0": f"{res['example_pi0']:.2f}",
        "ei_delta": f"{res['example_delta']:.2f}",
        "ei_sample_size": f"{res['sample_size_example']:.0f}",
    }
    rows = [
        "| Panel | Price quintile | Entries | Mean ask | Break-even | Hit rate | 95% Wilson |",
        "|---|---|---|---|---|---|---|",
    ]
    for panel in ("planted", "null"):
        r = res[panel]
        out[f"ei_{panel}_entries"] = f"{r['n_entries']:,}"
        out[f"ei_{panel}_legs"] = f"{r['n_legs']:,}"
        out[f"ei_{panel}_dates"] = f"{r['n_dates']:,}"
        for key in ("hit", "ask", "fee", "gap", "expected_gap", "max_expected_gap_all_legs"):
            out[f"ei_{panel}_{key}"] = f"{r[key]:.4f}"
        for key in ("mean_return", "gbar_over_qbar", "price_term", "jensen_term", "cov_term"):
            out[f"ei_{panel}_{key}"] = f"{r[key]:.4f}"
        out[f"ei_{panel}_gap_lo"] = f"{r['gap_ci'][0]:.4f}"
        out[f"ei_{panel}_gap_hi"] = f"{r['gap_ci'][1]:.4f}"
        out[f"ei_{panel}_gap_zero"] = _zero_position(r["gap_ci"])
        out[f"ei_{panel}_expected_position"] = _interval_position(r["expected_gap"], r["gap_ci"])
        above = below = points_above = 0
        for k, b in enumerate(r["bins"], start=1):
            even = b["mean_ask"] * (1.0 + res["fee_rate"])
            above += b["wilson_lo"] > even
            below += b["wilson_hi"] < even
            points_above += b["hit"] > even
            rows.append(
                f"| {panel} | {k} | {b['n']} | {b['mean_ask']:.3f} | {even:.3f} "
                f"| {b['hit']:.3f} | {b['wilson_lo']:.3f} to {b['wilson_hi']:.3f} |"
            )
        out[f"ei_{panel}_bins"] = f"{len(r['bins'])}"
        out[f"ei_{panel}_bins_above"] = f"{above}"
        out[f"ei_{panel}_bins_below"] = f"{below}"
        out[f"ei_{panel}_bins_include"] = f"{len(r['bins']) - above - below}"
        out[f"ei_{panel}_points_above"] = f"{points_above}"
    out["ei_table"] = "\n".join(rows)
    lo, hi = res["null"]["gap_ci"]
    out["ei_null_gap_note"] = (
        "An interval that includes zero does not show that these entries break even: their "
        "expected gap is negative, and this sample does not separate the realised gap from zero."
        if lo <= 0.0 <= hi
        else ""
    )
    return out


def _control_values(res: dict[str, Any]) -> dict[str, str]:
    """Placeholders of the forecast-free controls demo (section 6.4)."""
    out = {
        "ct_days": f"{res['n_days']:,}",
        "ct_cells": f"{res['cells_per_day']}",
        "ct_boot": f"{res['n_boot']:,}",
        "ct_min_edge": f"{res['min_edge']:g}",
        "ct_fee_rate": f"{res['fee_rate']:g}",
        "ct_half_spread": f"{res['half_spread']:g}",
        "ct_tick": f"{res['tick']:g}",
        "ct_info_sd": f"{res['forecast_edge']['info_sd']:g}",
        "ct_price_bias": f"{res['price_edge']['price_bias']:g}",
    }
    sets = [
        "| Panel | Leg set | Legs | Dates | Mean ask | Hit rate | Break-even | Gap "
        "| 95% interval | Expected gap |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    diffs = [
        "| Panel | Comparison | Dates | Mean difference | 95% interval | Expected difference |",
        "|---|---|---|---|---|---|",
    ]
    inside = checked = 0

    def interval(ci: list[float]) -> str:
        return f"{ci[0]:.4f} to {ci[1]:.4f}"

    for panel in ("forecast_edge", "price_edge"):
        r = res[panel]
        for key, label in (
            ("strategy", "strategy"),
            ("favourite", "market favourite"),
            ("matched", "price-matched"),
        ):
            ci, expected = r[f"{key}_gap_ci"], r[f"{key}_expected_gap"]
            inside += ci[0] <= expected <= ci[1]
            checked += 1
            sets.append(
                f"| {panel} | {label} | {r[f'{key}_n']:,} | {r[f'{key}_n_dates']:,} "
                f"| {r[f'{key}_ask']:.3f} | {r[f'{key}_hit']:.3f} "
                f"| {r[f'{key}_break_even']:.3f} | {r[f'{key}_gap']:.4f} | {interval(ci)} "
                f"| {expected:.4f} |"
            )
            out[f"ct_{panel}_{key}_n"] = f"{r[f'{key}_n']:,}"
            out[f"ct_{panel}_{key}_expected"] = f"{expected:.4f}"
            out[f"ct_{panel}_{key}_zero"] = _zero_position(ci)
        for key, label in (("favourite", "market favourite"), ("matched", "price-matched")):
            ci, expected = r[f"diff_{key}_ci"], r[f"diff_{key}_expected"]
            inside += ci[0] <= expected <= ci[1]
            checked += 1
            diffs.append(
                f"| {panel} | strategy minus {label} | {r[f'diff_{key}_n_dates']:,} "
                f"| {r[f'diff_{key}']:.4f} | {interval(ci)} | {expected:.4f} |"
            )
            out[f"ct_{panel}_diff_{key}_expected"] = f"{expected:.4f}"
            out[f"ct_{panel}_diff_{key}_zero"] = _zero_position(ci)
        out[f"ct_{panel}_unmatched"] = f"{r['n_unmatched']:,}"
        out[f"ct_{panel}_matched_legs"] = f"{r['n_matched_legs']:,}"
        out[f"ct_{panel}_favourite_entries"] = f"{r['n_favourite_entries']:,}"
        out[f"ct_{panel}_entry_ask"] = f"{r['matched_entry_ask']:.3f}"
        out[f"ct_{panel}_match_ask"] = f"{r['matched_ask']:.3f}"
        out[f"ct_{panel}_distance"] = f"{r['matched_abs_ask_distance']:.3f}"
    shift = res["forecast_edge"]["matched_true_minus_market"]
    out["ct_matched_shift"] = f"{shift:.4f}"
    out["ct_set_table"] = "\n".join(sets)
    out["ct_diff_table"] = "\n".join(diffs)
    out["ct_inside"] = f"{inside}"
    out["ct_checked"] = f"{checked}"

    fav = res["forecast_edge"]
    lo, hi = fav["favourite_gap_ci"]
    out["ct_forecast_favourite_note"] = (
        "An interval that includes zero does not show that the favourite breaks even: its "
        "expected gap is negative."
        if lo <= 0.0 <= hi and fav["favourite_expected_gap"] < 0.0
        else ""
    )
    price = res["price_edge"]
    out["ct_price_structure_note"] = (
        "Choosing by price alone, with no forecast, is enough to profit in this panel."
        if price["favourite_gap_ci"][0] > 0.0
        else ""
    )
    out["ct_price_favourite_note"] = (
        "The negative difference is not an error: per contract, picking by price alone earned more "
        "on these dates than the rule did."
        if price["diff_favourite_ci"][1] < 0.0
        else ""
    )
    lo, hi = price["diff_matched_ci"]
    out["ct_price_matched_note"] = (
        "An interval that includes zero does not show that the expected difference is zero."
        if lo <= 0.0 <= hi
        else "The interval excludes zero although the model has no information beyond the price."
    )
    return out


def _sizing_values(res: dict[str, Any]) -> dict[str, str]:
    """Placeholders of the size-curve demo (section 6.5)."""
    out = {
        "sz_days": f"{res['n_days']:,}",
        "sz_cells": f"{res['cells_per_day']}",
        "sz_info_sd": f"{res['info_sd']:g}",
        "sz_min_edge": f"{res['min_edge']:g}",
        "sz_fee_rate": f"{res['fee_rate']:g}",
        "sz_levels": f"{res['n_levels']}",
        "sz_level_step": f"{res['level_step']:g}",
        "sz_level_size": f"{res['level_size']:g}",
        "sz_tick": f"{res['tick']:g}",
        "sz_step": f"{res['stake_step']:g}",
        "sz_max": f"{res['stake_max']:g}",
        "sz_q": f"{res['lower_q']:g}",
        "sz_boot": f"{res['n_boot']:,}",
        "sz_ci_level": f"{100 * res['ci_level']:g}",
        "sz_entries": f"{res['n_entries']:,}",
        "sz_dates": f"{res['n_dates']:,}",
        "sz_s_star": f"{res['s_star']:g}",
        "sz_s_star_lo": f"{res['s_star_ci'][0]:g}",
        "sz_s_star_hi": f"{res['s_star_ci'][1]:g}",
        "sz_s_star_true": f"{res['s_star_true']:g}",
        "sz_true_position": _interval_position(res["s_star_true"], res["s_star_ci"]),
        "sz_s_lb": f"{res['s_lb']:g}",
    }
    gap = res["s_lb"] - res["s_star"]
    out["sz_lb_position"] = "equal to" if gap == 0 else "below" if gap < 0 else "above"
    out["sz_lb_note"] = (
        " A maximiser of zero means that the lower curve is above zero at no stake on the grid."
        if res["s_lb"] == 0
        else ""
    )
    for key, curve in (("s0", "realised"), ("s0_true", "expected")):
        out[f"sz_{key}_sentence"] = (
            f"The {curve} curve has no return to zero above its maximiser on this grid."
            if res[key] is None
            else f"The {curve} curve is first back at or below zero, above its maximiser, at "
            f"{res[key]:g} dollars."
        )
    rows = [
        "| Stake per entry | Dollars | Realised total PnL | Lower curve | Expected total PnL |",
        "|---|---|---|---|---|",
    ]
    for key, label in (("s_star", "$s^*$ (in-sample maximiser)"), ("s_lb", "$s_{lb}$")):
        rows.append(
            f"| {label} | {res[key]:g} | {res[f'pnl_at_{key}']:,.0f} "
            f"| {res[f'lb_at_{key}']:,.0f} | {res[f'expected_at_{key}']:,.0f} |"
        )
    at = res["stakes"].index(res["s_star_true"])
    rows.append(
        f"| planted maximiser | {res['s_star_true']:g} | {res['total_pnl'][at]:,.0f} "
        f"| {res['lb_curve'][at]:,.0f} | {res['expected_at_s_star_true']:,.0f} |"
    )
    out["sz_table"] = "\n".join(rows)
    return out


def _stale_values(res: dict[str, Any]) -> dict[str, str]:
    """Placeholders of the stale-quote cap demo (section 6.6)."""
    ref = res["reference"]
    n_stale, n_fresh = res["n_stale_legs"], res["n_legs"] - res["n_stale_legs"]
    out = {
        "st_days": f"{res['n_days']:,}",
        "st_cells": f"{res['cells_per_day']}",
        "st_info_sd": f"{res['info_sd']:g}",
        "st_fraction": f"{res['stale_fraction']:g}",
        "st_drift_sd": f"{res['stale_drift_sd']:g}",
        "st_cap": f"{res['max_age_min']:g}",
        "st_min_edge": f"{res['min_edge']:g}",
        "st_fee_rate": f"{res['fee_rate']:g}",
        "st_boot": f"{res['n_boot']:,}",
        "st_ci_level": f"{100 * res['ci_level']:g}",
        "st_legs": f"{res['n_legs']:,}",
        "st_stale_legs": f"{n_stale:,}",
        "st_oldest_kept": f"{res['oldest_kept_min']:.1f}",
        "st_youngest_dropped": f"{res['youngest_dropped_min']:.1f}",
        "st_uncapped_n": f"{res['n_uncapped']:,}",
        "st_capped_n": f"{res['n_capped']:,}",
        "st_ref_n": f"{ref['n_uncapped']:,}",
        "st_forgone": f"{ref['n_uncapped'] - res['n_capped']:,}",
        "st_gap_uncapped": f"{res['gap_uncapped']:.4f}",
        "st_gap_capped": f"{res['gap_capped']:.4f}",
        "st_gap_executable": f"{res['gap_executable']:.4f}",
        "st_gap_oracle": f"{res['gap_oracle']:.4f}",
        "st_phantom": f"{res['phantom_uncapped']:.4f}",
        "st_phantom_capped": f"{res['phantom_capped']:g}",
        "st_executable_zero": _zero_position(res["gap_executable_ci"]),
        "st_capped_zero": _zero_position(res["gap_capped_ci"]),
        "st_oracle_position": _interval_position(res["gap_oracle"], res["gap_capped_ci"]),
        "st_n_stale_selected": f"{res['n_stale_selected']:,}",
        "st_rate_stale": f"{100 * res['n_stale_selected'] / n_stale:.1f}",
        "st_rate_fresh": f"{100 * res['n_fresh_selected'] / n_fresh:.1f}",
        "st_share_legs": f"{100 * n_stale / res['n_legs']:.1f}",
        "st_share_entries": f"{100 * res['n_stale_selected'] / res['n_uncapped']:.1f}",
        "st_move_all": f"{res['stale_move_all_legs']:.4f}",
        "st_move_selected": f"{res['stale_move']:.4f}",
        "st_move_all_lo": f"{res['stale_move_all_legs_ci'][0]:.4f}",
        "st_move_all_hi": f"{res['stale_move_all_legs_ci'][1]:.4f}",
        "st_move_all_zero": _zero_position(res["stale_move_all_legs_ci"]),
        "st_residual": f"{res['stale_residual']:.4f}",
        "st_residual_lo": f"{res['stale_residual_ci'][0]:.4f}",
        "st_residual_hi": f"{res['stale_residual_ci'][1]:.4f}",
        "st_residual_zero": _zero_position(res["stale_residual_ci"]),
    }
    out["st_oracle_note"] = (
        ""
        if out["st_oracle_position"] == "lies inside"
        else " That difference has expectation zero, so this is a sampling miss of the interval."
    )
    out["st_residual_note"] = (
        ""
        if out["st_residual_zero"] == "includes zero"
        else " Its expectation is zero, so this is a sampling miss of the interval."
    )
    out["st_executable_note"] = (
        " An interval that includes zero does not show that the expected gap is zero."
        if out["st_executable_zero"] == "includes zero"
        else ""
    )
    out["st_move_all_note"] = (
        ""
        if out["st_move_all_zero"] == "includes zero"
        else " The interval for this sample nevertheless excludes zero."
    )
    out["st_selection_note"] = (
        "The difference between the two averages comes from selection: the rule enters where the "
        "quoted price looks low against the model."
        if res["stale_move"] > res["stale_move_all_legs"]
        else ""
    )
    out["st_lower_note"] = (
        "The capped gap is lower than the uncapped one, but the two are not comparable as profit: "
        "the uncapped figure is scored at quoted prices and contains the phantom."
        if res["gap_capped"] < res["gap_uncapped"]
        else ""
    )
    left = res["stale_true_p"] - res["stale_break_even_fresh"]
    out["st_stale_expected_fresh"] = f"{left:.4f}"
    out["st_cost_note"] = (
        "So in expectation, at one contract per entry, the capped run earns less in total than "
        "the uncapped run filled at fresh prices. What the cap delivers here is a score at quoted "
        "prices with no phantom in it, not more profit."
        if left > 0.0
        else ""
    )
    out["st_hit_note"] = (
        "The stale entries hit less often than the fresh ones, and their mean true probability is "
        "lower too."
        if res["stale_hit"] < res["fresh_hit"] and res["stale_true_p"] < res["fresh_true_p"]
        else ""
    )
    sets = [
        "| Entry set | Entries | Dates | Hit rate | Price plus fee | Gap "
        f"| {out['st_ci_level']}% interval | Expected gap |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r, key, label in (
        (res, "uncapped", "uncapped, at the quoted ask"),
        (res, "capped", "capped, at the quoted ask"),
        (res, "executable", "uncapped, at the fresh ask"),
        (ref, "uncapped", "reference: no stale books"),
    ):
        lo, hi = r[f"gap_{key}_ci"]
        sets.append(
            f"| {label} | {r[f'n_{key}']:,} | {r[f'n_dates_{key}']:,} | {r[f'hit_{key}']:.3f} "
            f"| {r[f'break_even_{key}']:.3f} | {r[f'gap_{key}']:.4f} | {lo:.4f} to {hi:.4f} "
            f"| {r[f'expected_{key}']:.4f} |"
        )
    out["st_set_table"] = "\n".join(sets)
    groups = [
        "| Uncapped entries | Entries | Hit rate | Mean true probability "
        "| Quoted ask plus fee | Fresh ask plus fee |",
        "|---|---|---|---|---|---|",
    ]
    for key, label in (("stale", "stale books"), ("fresh", "fresh books")):
        groups.append(
            f"| {label} | {res[f'n_{key}_selected']:,} | {res[f'{key}_hit']:.3f} "
            f"| {res[f'{key}_true_p']:.3f} | {res[f'{key}_break_even']:.3f} "
            f"| {res[f'{key}_break_even_fresh']:.3f} |"
        )
    out["st_group_table"] = "\n".join(groups)
    return out


def render(
    skill: dict[str, Any], bt: dict[str, Any], comp: dict[str, Any], template: str | None = None
) -> str:
    """The report text for the given results."""
    text = TEMPLATE.read_text() if template is None else template
    vals = values(skill, bt, comp)
    missing = sorted(set(_PLACEHOLDER.findall(text)) - set(vals))
    if missing:
        raise KeyError(f"template placeholders without a value: {missing}")
    return _PLACEHOLDER.sub(lambda m: vals[m[1]], text)


def write_report(reports: Path = REPORTS) -> Path:
    skill = json.loads((reports / "forecast_skill.json").read_text())
    bt = json.loads((reports / "backtest.json").read_text())
    comp = json.loads((reports / "companion.json").read_text())
    path = reports / "REPORT.md"
    path.write_text(render(skill, bt, comp))
    return path


if __name__ == "__main__":
    print(write_report(Path(sys.argv[1]) if len(sys.argv) > 1 else REPORTS))
