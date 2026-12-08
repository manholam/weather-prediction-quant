"""Generated blocks of ``README.md``: the results bullets and the static badges.

A block is the text between ``<!-- name:start -->`` and ``<!-- name:end -->``. The results block is
filled from the three results files (``make demo``); the badges block from a full test run
(``make badges``).

``python -m weather_pm_quant.reporting.readme results`` rewrites the results block;
``... badges <n_tests> <coverage_pct>`` and ``... badges-from-run <pytest output> <coverage.json>``
rewrite the badges block.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from weather_pm_quant.reporting import golden
from weather_pm_quant.reporting.render import values

ROOT = Path(__file__).resolve().parents[3]
README = ROOT / "README.md"
_REPO = "manholam/weather-prediction-quant"
_PASSED = re.compile(r"\b(\d+) passed\b[^\n]* in [\d.]+s")
_PLACEHOLDER = re.compile(r"<<([a-z0-9_]+)>>")

_RESULTS = """\
- **Forecast skill (real data).** Out of sample over <<n_dates>> dates and three cities (New York,
  Chicago, London proxied by Heathrow), Gaussian EMOS reaches a pooled standardised CRPS of
  <<crps_emos>>, against <<crps_raw>> for the raw GFS day-ahead forecast (uncorrected: no bias or
  spread calibration) and <<crps_clim>> for climatology (a perfectly calibrated Gaussian climatology
  would score about <<crps_calibrated>>). That is a relative skill
  CRPSS = 1 - CRPS_EMOS / CRPS_raw of <<crpss_raw>>% against raw GFS and <<crpss_clim>>% against
  climatology. The one pre-specified Diebold-Mariano test of EMOS against raw NWP (fixed before the
  run; self-declared, no external registry) gives statistic <<dm_stat>>, with a 95% Newey-West
  interval of <<dm_ci_lo>> to <<dm_ci_hi>> for the difference in mean CRPS (EMOS minus raw). Dates
  are serially dependent, so the p-value (<<dm_p>>) is asymptotic and indicative only.
- **The as-of guard removes a planted look-ahead leak.** The negative control: on simulated order
  books with no edge, the guarded replay makes <<fills_null_guarded_cross>> fills at the touch and
  earns <<pct_null_guarded_mid>>% of the daily bankroll per day at the midpoint
  (<<fills_null_guarded_mid>> fills, t = <<t_null_guarded_mid>>). For illustration only, a replay
  that joins on the target date alone, and so reads a same-day revision, earns a spurious profit on
  the same books; its size depends on the weight given to the leak.
- **The harness recovers a planted edge.** With an edge of <<planted_delta>> forecast sigmas the
  estimate is <<rec_planted>> (95% interval <<rec_planted_lo>> to <<rec_planted_hi>>). With no edge
  the test rejects in <<fpr_pct>>% of simulations at a nominal 5%. 80% power takes about
  <<power_mc_1>> simulated days at <<power_d_1>> sigma (exact noncentral-t requirement:
  <<power_ex_1>>, Monte Carlo SE about <<power_se_1>> days) and <<power_mc_3>> days at
  <<power_d_3>> sigma (exact: <<power_ex_3>>).
- **Multiplicity screen: recovers the planted cells, in part.** Of <<mult_planted>> planted cells
  among <<mult_m>>, the four cumulative filters keep <<mult_planted_wilson>> on average. The mean
  number of null cells passing is <<mult_null_raw>> at the first filter (raw p < 0.05) and
  <<mult_null_wilson>> after all four. A share of <<mult_fwer_wilson>> of screens still passes at
  least one null cell.
- **Skill against the market: recovers the planted information.** A walk-forward blend of model and
  market gains <<ms_planted_gain_vs_market_recal>> in Brier score over the recalibrated market, an
  interval that <<ms_planted_gain_vs_market_recal_zero>>. With no information planted the gain is
  <<ms_null_gain_vs_market_recal>>, an interval that <<ms_null_gain_vs_market_recal_zero>>. The
  overconfident raw model alone gains <<ms_planted_delta_bs>> over the market in the planted panel,
  an interval that <<ms_planted_delta_bs_zero>>.
- **Edge identity: recovers the planted gap.** Hit rate minus ask minus fee is <<ei_planted_gap>>
  per contract (95% interval <<ei_planted_gap_lo>> to <<ei_planted_gap_hi>>); the planted expected
  gap, <<ei_planted_expected_gap>>, <<ei_planted_expected_position>> it. In the null panel the gap
  is <<ei_null_gap>> (<<ei_null_gap_lo>> to <<ei_null_gap_hi>>) against an expected
  <<ei_null_expected_gap>>.
- **Price-only controls: recovers the planted source of profit.** Where the model has information
  the market lacks, the rule beats the price-matched legs it passed over by <<ct_diff_matched>> per
  contract (95% interval <<ct_diff_matched_lo>> to <<ct_diff_matched_hi>>; expected
  <<ct_forecast_edge_diff_matched_expected>>). Where the only edge is a biased price, buying the
  market favourite with no forecast has a gap of <<ct_price_favourite_gap>>
  (<<ct_price_favourite_lo>> to <<ct_price_favourite_hi>>; expected
  <<ct_price_edge_favourite_expected>>).
- **Size curve on a depth ladder: recovers the planted best stake within its interval.** The
  in-sample best stake per entry is <<sz_s_star>> dollars (<<sz_ci_level>>% interval
  <<sz_s_star_lo>> to <<sz_s_star_hi>>); the planted one, <<sz_s_star_true>> dollars,
  <<sz_true_position>> that interval.
- **Stale-quote cap: recovers the planted fresh-book result.** At quoted prices the uncapped gap is
  <<st_gap_uncapped>> per contract, of which <<st_phantom>> comes from quoted prices
  no longer on offer. With the cap the gap is <<st_gap_capped>> (<<st_ci_level>>% interval
  <<st_capped_lo>> to <<st_capped_hi>>), and its planted
  expected value, <<st_gap_oracle>>, <<st_oracle_position>> that interval. The cap removes
  the phantom; it does not add profit."""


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


def render_results(skill: dict[str, Any], bt: dict[str, Any], comp: dict[str, Any]) -> str:
    """The bullets of the README results section, every result taken from the results files."""
    vals = values(skill, bt, comp)
    forecast = comp["control"]["forecast_edge"]
    price = comp["control"]["price_edge"]
    lo, hi = comp["stale"]["gap_capped_ci"]
    vals |= {
        "crps_calibrated": f"{1.0 / math.sqrt(math.pi):.3f}",
        "ct_diff_matched": f"{forecast['diff_matched']:.4f}",
        "ct_diff_matched_lo": f"{forecast['diff_matched_ci'][0]:.4f}",
        "ct_diff_matched_hi": f"{forecast['diff_matched_ci'][1]:.4f}",
        "ct_price_favourite_gap": f"{price['favourite_gap']:.4f}",
        "ct_price_favourite_lo": f"{price['favourite_gap_ci'][0]:.4f}",
        "ct_price_favourite_hi": f"{price['favourite_gap_ci'][1]:.4f}",
        "st_capped_lo": f"{lo:.4f}",
        "st_capped_hi": f"{hi:.4f}",
    }
    return _PLACEHOLDER.sub(lambda m: vals[m[1]], _RESULTS)


def parse_pytest_passed(summary: str) -> int:
    """The passed count from the last pytest summary line in ``summary``."""
    found = _PASSED.findall(summary)
    if not found:
        raise ValueError("no pytest summary line with a passed count")
    return int(found[-1])


def _rewrite(readme: Path, name: str, block: str) -> None:
    readme.write_text(replace_block(readme.read_text(), name, block))


def write_results(readme: Path = README, reports: Path = golden.REPORTS) -> Path:
    """Rewrite the results block from the committed reports."""
    _rewrite(readme, "results", render_results(*golden.load_reports(reports)))
    return readme


def main(argv: Sequence[str], readme: Path = README) -> None:
    match list(argv):
        case ["results"]:
            write_results(readme)
        case ["badges", n_tests, coverage_pct]:
            _rewrite(readme, "badges", render_badges(int(n_tests), float(coverage_pct)))
        case ["badges-from-run", output, coverage]:
            n_tests_run = parse_pytest_passed(Path(output).read_text())
            percent = json.loads(Path(coverage).read_text())["totals"]["percent_covered"]
            _rewrite(readme, "badges", render_badges(n_tests_run, float(percent)))
        case _:
            raise SystemExit("usage: readme results | badges N PCT | badges-from-run OUT JSON")


if __name__ == "__main__":
    main(sys.argv[1:])
