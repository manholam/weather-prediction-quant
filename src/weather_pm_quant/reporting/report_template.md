<!-- Generated from report_template.md by `make demo`. Edit the template, not this file. -->

# Does a simple public forecast beat real market prices?

Every claim here is tested on real public data, using only what was known at the time, and reported
whichever way it falls.

**No.** Over <<n_dates_market>> dates the forecast's Brier score was <<brier_emos>> against
<<brier_market>> for the market's own prices: a difference of <<diff>> (95% interval <<diff_ci>>),
forecast minus market.

Contents: [the market test](#1-the-market-test), [forecast skill](#2-forecast-skill),
[how much data it takes](#3-what-counts-as-evidence), [limitations](#limitations),
[reproducing](#reproducing).

## 1. The market test

### Method

The analysis plan, [`docs/ANALYSIS_PLAN.md`](../docs/ANALYSIS_PLAN.md), was published before the
result (commit `<<plan_commit>>`). It is self-declared: the time it was pushed to GitHub is the
only outside record.

<<result_text>>

In short:

- Polymarket daily-maximum events for New York, Chicago and London, <<market_first>> to
  <<market_last>>: <<n_dates_market>> dates and <<n_events>> events of 11 exclusive buckets.
  <<dates_left_out>> is left out: two cities have no complete book.
- Forecast: the GFS day-ahead maximum at each city's airport, calibrated by Gaussian EMOS on the
  365 days that end two days before the target.
- Market probability: each bucket's mid price divided by the sum of the mids, from the last book
  known when the forecast is assumed to be known.
- Score: the Brier score summed over an event's buckets, averaged over cities on each date.
- One test: Diebold-Mariano on the per-date differences, two-sided, Newey-West with <<diff_lags>>
  lags and the small-sample correction.

### Result

![Brier score of the market, the calibrated forecast and climatology, and the difference between forecast and market with its 95% interval](figures/market_comparison.png)

| | Market | Calibrated forecast | Climatology |
|---|---|---|---|
| Brier score | <<brier_market>> | <<brier_emos>> | <<brier_clim>> |
| Log score (floor <<log_floor>>) | <<log_market>> | <<log_emos>> | <<log_clim>> |

Forecast minus market: <<diff>>, 95% interval <<diff_ci>>, t = <<diff_t>>, <<diff_p>>.

The row of the plan's table that applies is **<<plan_row>>**:

> <<plan_conclusion>>

Secondary, never used to overrule the test: a whole-date bootstrap interval of <<diff_boot_ci>> for
the same difference, and a log score difference of <<log_diff>> (bootstrap interval <<log_ci>>).

**Could this much data tell?** With this run's standard error, the smallest difference that
<<n_dates_market>> dates would detect with <<mdd_power>> power is <<mdd>>. The gap found,
<<diff_abs>>, is larger than that. A difference much smaller than <<mdd>> would probably have been
missed. This figure uses the run's own standard error, so it describes the data's resolution and
is not an independent power calculation.

### Descriptive results, with no test

**Margin in the prices.** On the <<n_events>> test events the mean sum of an event's mid prices
minus one is <<overround>>.

**Five-contract rule.** Buy <<rule_contracts>> contracts of every bucket whose forecast probability
exceeds the cost, walking the real ask ladder and paying the recorded fee:
<<rule_entries>> entries, <<rule_wins>> wins, <<rule_empty>> dates without an entry. Hit rate
<<rule_hit>> minus price <<rule_ask>> minus fee <<rule_fee>> is <<rule_gap>> per contract
(whole-date bootstrap interval <<rule_ci>>). The interval includes zero; this is not a test.

**Cost of filling.** Over <<n_books>> books, one per bucket:

<<cost_table>>

Prices are per contract, where 1 is certainty. The third column's set of books shrinks as the stake
grows. The fourth holds it fixed at the books that fill the largest stake, a small set.

**Stale quotes.** Mean absolute difference between a quote some hours old and the quote at the
decision, in price units (1 is certainty):

<<stale_table>>

![Fill cost above the best ask by stake, and the error of an old quote by age](figures/execution.png)

**Kelly stakes.** At <<kelly_fraction>> of full Kelly, sizing an event's buckets jointly stakes
<<kelly_joint>> of bankroll per event on average (<<kelly_pos_joint>> positions), against
<<kelly_separate>> (<<kelly_pos_separate>> positions) one bucket at a time. The joint stakes are
larger because exclusive buckets hedge each other. One tenth of the full-Kelly solution limits
exposure; it is not itself optimal. These are stakes only: no profit is computed.

**Removing the margin.** Two ways to turn the mid prices of a bucket set into probabilities,
dividing by their sum and the power method, on the decision books of every complete event. No
forecast or outcome is involved, and neither is claimed to be right.

<<devig_table>>

## 2. Forecast skill

Daily maximum at LaGuardia, O'Hare and London City, from public METAR reports. Three Gaussian
forecasts are fitted on a rolling 365-day window, each reading only rows known when the day-ahead
forecast is: climatology, the raw GFS value with its own error spread, and EMOS. Scores are CRPS
divided by the climatological spread, averaged over cities per date. Out of sample, <<skill_first>>
to <<skill_last>> (<<n_dates_skill>> dates, <<n_city_days>> city-days):

| | Climatology | Raw GFS | EMOS |
|---|---|---|---|
| Known at the time | <<crps_clim>> | <<crps_raw>> | <<crps_emos>> |
| With deliberate look-ahead | <<crps_clim>> | <<leak_crps_raw>> | <<leak_crps_emos>> |

EMOS improves on raw GFS by <<crpss_raw>> and on climatology by <<crpss_clim>>. The one test,
Diebold-Mariano of EMOS against raw GFS (<<dm_lags>> lags, small-sample correction), gives
statistic <<dm_stat>>, <<dm_p>>; the difference in mean score is <<dm_diff>> (95% Newey-West
interval <<dm_ci>>; date bootstrap <<dm_boot_ci>>).

Added after the fact, as a robustness check: with <<long_lags>> Newey-West lags instead of
<<dm_lags>>, the 95% interval of the difference is <<long_ci>>.

An earlier version scored against NOAA daily records, with Heathrow for London, and found 15.8%
over raw GFS; the truth now comes from the airports the markets settle on. So this test is
a repeat on largely the same dates as the earlier version, not a blind one.

![Standardised CRPS of climatology, raw GFS and EMOS, each forecast beside its run with deliberate look-ahead](figures/forecast_skill.png)

**What a look-ahead bug would have claimed.** The second run replaces the day-ahead forecast with
the same-day version, which is not available when the decision is taken. On the same city-days it
appears to lower raw GFS's score by <<false_raw>> and EMOS's by <<false_emos>>. This is false skill.

**Publication delay.** The time a forecast could be had is assumed. Its one measured part is how
long NOAA's own file took to appear, which is a lower bound: the forecasts here come through
Open-Meteo, whose extra delay is not measured.

<<delay_table>>

## 3. What counts as evidence

The design of this part was fixed in
[`studies/resampling.py`](../src/weather_pm_quant/studies/resampling.py) before any of its
statistics was computed. It uses the forecast errors of the three airports, <<rs_first>> to
<<rs_last>> (<<rs_city_days>> city-days), and no market data.

**Shuffle the unit that was assigned.** One row per city, date and temperature threshold
(<<rs_rows>> rows on <<rs_dates>> dates). Half of the dates, or half of the <<rs_weeks>> weeks, are
put in one arm at random, so there is no effect to find. Over <<rs_sims>> assignments and
<<rs_perms>> rearrangements each, the share of tests with p <= 0.05 was:

| Assigned | Shuffled | Rejections (95% Wilson) |
|---|---|---|
| dates | rows | <<fpr_rows>> (<<fpr_rows_ci>>) |
| dates | dates | <<fpr_dates>> (<<fpr_dates_ci>>) |
| weeks | dates | <<fpr_week_dates>> (<<fpr_week_dates_ci>>) |
| weeks | weeks | <<fpr_weeks>> (<<fpr_weeks_ci>>) |

Shuffling the assigned unit holds its level by construction; the findings are the two rows where
it is not what is shuffled. The intervals cover the random assignment only: the weather is fixed.

![Share of placebo tests that reject, by the unit assigned and the unit shuffled](figures/false_positives.png)

**Detection by length.** The per-date difference between EMOS and raw GFS scores, tested in every
block of consecutive scored dates of a given length:

<<power_table>>

Blocks overlap, so the shares have no interval, and the longest length has one non-overlapping
block. The gain changes over time, so this is not the power for a fixed effect.

![Share of blocks of consecutive dates in which the test rejects, by block length](figures/detection_by_length.png)

**Weekday family.** Does the forecast error at an airport differ on one weekday from the other six?
There is no reason it should. <<wd_n_tests>> tests: <<wd_n_raw>> with raw p <= 0.05, <<wd_n_bh>> after
Benjamini-Hochberg, <<wd_n_holm>> after Holm. A broader weekday family had been explored on related
data while choosing data for this repository, so these are not a first look. All tests are listed
[at the end](#weekday-tests).

## Limitations

- The market test has <<n_dates_market>> dates, one season and three cities. With so few dates a
  Newey-West test rejects a true null more often than its nominal level.
- The test is not blind for the author, who researches and trades prediction markets.
- When the decision is taken the target day has begun (1 to 2 hours after local midnight), so
  prices may already reflect readings from that day. The comparison is one fixed public forecast
  against prices, not two forecasters with equal information.
- Open-Meteo's archive may differ from what was live, and the time a forecast was known is assumed.
- The order books come from the author's own archive of the public feed and cannot be downloaded
  again.
- A public model losing to the market says nothing about the author's live record, which uses a
  private forecast and is described in the paper.

## Reproducing

```
uv sync
make test         # lint, types and tests
make demo         # rerun the studies, check the market result, rewrite figures and this report
make agent-check  # a planted look-ahead bug must be caught by the tests
```

`make demo` does not rerun the market test. It reads the committed
[`market_comparison.json`](market_comparison.json), and fails if an input file or the study's code
has another hash than the one recorded, or if the forecasts rebuilt from the committed data differ
from [`market_forecasts.csv`](market_forecasts.csv), the file whose hash the result records.

The check covers the input files, the forecasts and the two study modules; the shared scoring and
execution code is covered by unit tests only.

The data's sources, licences and timing assumptions are in [`docs/sources.md`](../docs/sources.md).

## Weekday tests

<<wd_table>>
