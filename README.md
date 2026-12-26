# weather-prediction-quant

<!-- badges:start -->
[![ci](https://github.com/manholam/weather-prediction-quant/actions/workflows/ci.yml/badge.svg)](https://github.com/manholam/weather-prediction-quant/actions/workflows/ci.yml)
[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/manholam/weather-prediction-quant)
![python 3.12](https://img.shields.io/badge/python-3.12-blue)
![licence MIT](https://img.shields.io/badge/licence-MIT-green)
![tests](https://img.shields.io/badge/tests-374%20passed-brightgreen)
![coverage](https://img.shields.io/badge/coverage-94%25-brightgreen)
<!-- badges:end -->

Thesis: *validate the machinery on known truth before trusting it on real data.*\
All market results are synthetic by design; real data is used for forecast skill.

Companion code to the working paper *Edge or Noise at Small n*. [Read the paper (PDF)](https://manholam.com/research-paper.pdf).

**Who / where:** Manho Lam · [site](https://manholam.com) · [CV](https://manholam.com/cv.pdf) · [paper (PDF)](https://manholam.com/research-paper.pdf) · [this repo](https://github.com/manholam/weather-prediction-quant)

> **What this repository does and does not reproduce**
>
> - It demonstrates methods from the paper's §3-§4 and appendices on simulated order books and leg
>   panels with planted truth.
> - It measures forecast skill on real public data (NOAA GHCN-Daily, Open-Meteo GFS).
>   That forecast-skill study is not part of the paper.
> - It does not contain the data or strategy behind the paper's live-trading record (§6) or its
>   Polymarket study (§7, Appendix D), nor the market data behind §3.4 and §4.
> - Not implemented here: the date-clustered effective sample size and minimum detectable effect,
>   concentration and leave-one-city-out robustness, per-city dispersion tests, the ladder-centre
>   control, the candidate-universe rebuild, the selection-window split, the drawdown analysis and a
>   correlation-preserving null for the maximum (the simulated null here draws independent normals).
> - The paper's real-market numbers therefore cannot be re-derived from this repository.

## Results

<!-- results:start -->
- **Forecast skill (real data).** Out of sample over 718 dates and three cities (New York,
  Chicago, London proxied by Heathrow), Gaussian EMOS reaches a pooled standardised CRPS of
  0.215, against 0.255 for the raw GFS day-ahead forecast (uncorrected: no bias or
  spread calibration) and 0.630 for climatology (a perfectly calibrated Gaussian climatology
  would score about 0.564). That is a relative skill
  CRPSS = 1 - CRPS_EMOS / CRPS_raw of 15.8% against raw GFS and 65.9% against
  climatology. The one pre-specified Diebold-Mariano test of EMOS against raw NWP (fixed before the
  run; self-declared, no external registry) gives statistic -7.79, with a 95% Newey-West
  interval of -0.050 to -0.030 for the difference in mean CRPS (EMOS minus raw). Dates
  are serially dependent, so the p-value (p < 0.001) is asymptotic and indicative only.
- **The as-of guard removes a planted look-ahead leak.** The negative control: on simulated order
  books with no edge, the guarded replay makes 0 fills at the touch and
  earns 0.004% of the daily bankroll per day at the midpoint
  (64 fills, t = 0.7). For illustration only, a replay
  that joins on the target date alone, and so reads a same-day revision, earns a spurious profit on
  the same books; its size depends on the weight given to the leak.
- **The harness recovers a planted edge.** With an edge of 0.5 forecast sigmas the
  estimate is 0.471 (95% interval 0.397 to 0.544). With no edge
  the test rejects in 5.6% of simulations at a nominal 5%. 80% power takes about
  95 simulated days at 0.25 sigma (exact noncentral-t requirement:
  101, Monte Carlo SE about 7 days) and 26 days at
  0.5 sigma (exact: 27).
- **Multiplicity screen: recovers the planted cells, in part.** Of 10 planted cells
  among 500, the four cumulative filters keep 7.39 on average. The mean
  number of null cells passing is 25.67 at the first filter (raw p < 0.05) and
  0.16 after all four. A share of 0.16 of screens still passes at
  least one null cell.
- **Skill against the market: recovers the planted information.** A walk-forward blend of model and
  market gains 0.0094 [0.0054, 0.0133] in Brier score over the recalibrated market, an
  interval that lies above zero. With no information planted the gain is
  -0.0002 [-0.0005, 0.0000], an interval that includes zero. The
  overconfident raw model alone gains -0.0005 [-0.0084, 0.0070] over the market in the planted panel,
  an interval that includes zero.
- **Edge identity: recovers the planted gap.** Hit rate minus ask minus fee is 0.0716
  per contract (95% interval 0.0417 to 0.1040); the planted expected
  gap, 0.0866, lies inside it. In the null panel the gap
  is -0.0319 (-0.0722 to 0.0047) against an expected
  -0.0296.
- **Price-only controls: recovers the planted source of profit.** Where the model has information
  the market lacks, the rule beats the price-matched legs it passed over by 0.1639 per
  contract (95% interval 0.1326 to 0.1989; expected
  0.1638). Where the only edge is a biased price, buying the
  market favourite with no forecast has a gap of 0.0609
  (0.0339 to 0.0857; expected
  0.0546).
- **Size curve on a depth ladder: recovers the planted best stake within its interval.** The
  in-sample best stake per entry is 55 dollars (95% interval
  30 to 75); the planted one, 65 dollars,
  lies inside that interval.
- **Stale-quote cap: recovers the planted fresh-book result.** At quoted prices the uncapped gap is
  0.1022 per contract, of which 0.0440 comes from quoted prices
  no longer on offer. With the cap the gap is 0.0675 (95% interval
  0.0306 to 0.1040), and its planted
  expected value, 0.0861, lies inside that interval. The cap removes
  the phantom; it does not add profit.
<!-- results:end -->

![Pooled standardised CRPS of climatology, raw GFS and Gaussian EMOS out of sample on real data, and the paired EMOS minus raw difference with its Newey-West interval](reports/figures/forecast_skill.png)

![Cumulative PnL of the look-ahead-contaminated replay (red) and the as-of-guarded replay (blue), with no edge in the books (left) and a planted edge (right), as a percentage of the daily bankroll](reports/figures/leak_vs_guard.png)

Method, tables, limitations and next steps: [`reports/REPORT.md`](reports/REPORT.md), regenerated
from the result files by `make demo`. An interactive version of the power curve and the leak-versus-
guard PnL is the static page in [`site/`](site/) (Plotly.js over precomputed JSON, loaded from a CDN,
so the charts need an internet connection).

## Paper section to code map

Modules are under `src/weather_pm_quant/`; figures are under `reports/figures/`.

| Paper section | Method | Module | Test | Figure |
|---|---|---|---|---|
| §3.1 | Proper scores and Brier skill against the market | `evaluation/market_skill.py` | `tests/test_market_skill.py` | `market_skill.png` |
| §3.2 | Edge identity and per-dollar decomposition | `backtest/identity.py` | `tests/test_identity.py` | `edge_identity.png` |
| §3.3 | Date-clustered bootstrap, Newey-West, Wilson, power | `evaluation/inference.py`, `backtest/edge.py`, `backtest/identity.py` | `tests/test_evaluation.py`, `tests/test_backtest.py`, `tests/test_identity.py`, `tests/test_multiplicity.py` | `power_curve.png` |
| §3.4 | Multiplicity | `evaluation/multiplicity.py` | `tests/test_multiplicity.py` | `multiplicity.png` |
| §3.5 | As-of guard and walk-forward | `store/store.py`, `backtest/replay.py`, `evaluation/market_skill.py` | `tests/test_store.py`, `tests/test_backtest.py`, `tests/test_market_skill.py` | `leak_vs_guard.png` |
| §4 | Walk-forward recalibration | `evaluation/market_skill.py` | `tests/test_market_skill.py` | `market_skill.png` |
| §C.1 | Arrival-time leak | `backtest/revisions.py`, `backtest/replay.py` | `tests/test_backtest.py` | `leak_vs_guard.png` |
| §C.3 | Stale ladders | `backtest/stale.py` | `tests/test_stale.py` | `stale.png` |
| §D.3 | Controls that choose by price | `backtest/control.py` | `tests/test_control.py` | `control.png` |
| §D.4 | Hit rate against price (`hit_vs_ask_bins`) | `backtest/identity.py` | `tests/test_identity.py` | `edge_identity.png` |
| §F | Sizing: the size curve | `backtest/sizing.py` | `tests/test_sizing.py` | `sizing.png` |

## What this repository demonstrates

- **Proper scoring and calibration:** CRPS, Brier and log scores, skill against a market price,
  reliability slopes and walk-forward recalibration.
- **Inference under dependence and multiplicity:** Newey-West Diebold-Mariano, date-clustered
  bootstrap, Wilson bounds, Benjamini-Hochberg and a max-statistic hurdle, with power calculations.
- **Leakage-safe data design:** an append-only as-of store keyed on `known_at`, a causal replay and a
  purge between training and scoring.
- **Execution costs on simulated books:** fees, depth ladders, a stale-quote cap, Kelly sizing and a
  size curve.
- **Engineering:** `mypy --strict`, tests with coverage (see the badges), a golden-metric check in
  CI, SHA-pinned GitHub Actions and an offline `make demo` with fixed seeds.
- **Negative controls:** null panels and price-only controls are reported beside the planted results.

## Architecture

```mermaid
flowchart LR
    noaa["NOAA GHCN-D<br/>daily TMAX (truth)"] --> ingest
    om["Open-Meteo Previous-Runs<br/>GFS day-ahead"] --> ingest
    ingest --> sample[("committed Parquet sample")]
    sample -. "loaded in tests only" .-> store[("as-of store<br/>append-only Parquet + DuckDB")]
    sample --> forecast["forecast<br/>climatology, raw NWP, EMOS"]
    forecast --> evaluation["evaluation<br/>CRPS, Murphy, PIT, DM, bootstrap"]
    evaluation --> skill[/"reports/forecast_skill.json"/]
    gen["synthetic<br/>simulated books, planted edge"] --> markets["markets<br/>grid, de-vig, implied distribution"]
    markets --> backtest["backtest<br/>causal replay, fills, Kelly,<br/>edge detection, power"]
    evaluation --> backtest
    backtest --> bt[/"reports/backtest.json"/]
    legs["synthetic<br/>binary-leg panel, planted truth"] --> companion["companion<br/>paper demos"]
    evaluation --> companion
    backtest --> companion
    companion --> comp[/"reports/companion.json"/]
    skill --> reporting["reporting<br/>golden check, REPORT.md, README, page grids"]
    bt --> reporting
    comp --> reporting
    reporting --> out["reports/REPORT.md, README results<br/>site/ (interactive page)"]
```

## Design choices

- **Look-ahead is guarded against.** Rows carry a `known_at` time (for the real data, an assumed
  publication lag). The as-of store cannot return a row
  published after the query time; the leaky and guarded replays run the same strategy and differ only
  in what the forecast feed holds; the skill study trains on a window that ends two days before the
  target day. The studies do not read through the store: the skill study relies on that two-day
  training cut-off, and the guarded replay on its own feed, filled in `known_at` order.
- **Proper scoring, one pre-specified test** (fixed before the run; self-declared, no external
  registry). Forecasts are scored with closed-form Gaussian CRPS, pooled across cities on a unit-free
  standardised scale, and compared with a single Diebold-Mariano test (Newey-West variance,
  Harvey-Leybourne-Newbold correction), so the skill headline does not come from a search over
  comparisons.
- **Market logic is tested where the truth is known.** Simulated order books with a planted edge are
  the experimental design: de-vig methods are judged by round-trip recovery on hand-built books, and
  the edge test by its false-positive rate and power curve.
- **Data hygiene.** A one-day date shift in the London station series and an API daylight-saving
  labelling error were found and corrected; the evidence is in [`docs/sources.md`](docs/sources.md).
- **Reproducible and guarded.** Frozen dataclasses at module boundaries, fixed seeds, strict typing,
  and a tolerance-based golden check on curated metrics; everything reruns offline from the
  committed sample.

## Quickstart

Prerequisites: [`uv`](https://docs.astral.sh/uv/), `make` and `git`; uv installs Python 3.12.

```
uv sync
make test    # ruff, mypy --strict, pytest with coverage
make demo    # offline end-to-end run (about a minute): skill, backtest, companion demos, figures, report
make site    # build the static Pages artifact into build/site
make bench   # timing of the bootstrap, power-curve and companion demo steps
make badges  # rerun the tests and rewrite the test-count and coverage badges
make fetch   # optional: live Polymarket snapshot into the gitignored data/raw/
```

The repository also opens in GitHub Codespaces through the badge above. The repository layout and
the evaluation library are described at the end of the report.

## Data and attribution

Forecast skill is measured on the real data below; market studies run on simulated order books and
leg panels with known ground truth. Sources, stations, window, the `known_at` assumption and licences are in
[`docs/sources.md`](docs/sources.md); the venue's contract structure and the parser's data-quality
checks are in [`docs/POLYMARKET.md`](docs/POLYMARKET.md).

- **Observations:** NOAA GHCN-Daily daily maximum temperature, public domain. Menne et al. (2012),
  J. Atmos. Oceanic Technol. 29, 897-910, doi:10.1175/JTECH-D-11-00103.1. Stations are each city's
  principal airport station; for London the Heathrow series from ECA&D (Klein Tank et al. 2002,
  Int. J. Climatol. 22, 1441-1453) is used as a proxy.
- **Forecasts:** Open-Meteo.com Previous-Runs API (GFS), [CC BY 4.0](https://open-meteo.com/en/licence);
  daily maxima are derived from hourly values. Zippenfenig (2023), doi:10.5281/ZENODO.7970649.
- **Sample:** `data/sample/` holds the committed series and seeded Polymarket-shaped fixtures, with url,
  licence, fetch time and SHA-256 per file in `data/sample/MANIFEST.json`.

## Licence

Code: MIT, see [`LICENSE`](LICENSE). The licence covers the code; the data under `data/sample/` keeps
its sources' terms above.
