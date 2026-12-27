<!-- Generated from report_template.md by `make demo`. Edit the template, not this file. -->

# Does a simple public forecast beat real market prices?

Every claim here is tested on real public data, using only what was known at the time, and reported
whichever way it falls.

**No.** Over 52 dates the forecast's Brier score was 0.760 against
0.621 for the market's own prices: a difference of +0.139 (95% interval 0.084 to 0.194),
forecast minus market.

Contents: [the market test](#1-the-market-test), [forecast skill](#2-forecast-skill),
[how much data it takes](#3-what-counts-as-evidence), [limitations](#limitations),
[reproducing](#reproducing).

## 1. The market test

### Method

The analysis plan, [`docs/ANALYSIS_PLAN.md`](../docs/ANALYSIS_PLAN.md), was published before the
result (commit `17b2238`). It is self-declared: the time it was pushed to GitHub is the
only outside record.

The result was written by commit `8fd8fd1`, whose source tree has the hash printed in the plan. Unused code was removed afterwards. The run followed the push of the plan at once: this shows the order, not a long freeze.

In short:

- Polymarket daily-maximum events for New York, Chicago and London, 2026-08-24 to
  2026-10-15: 52 dates and 156 events of 11 exclusive buckets.
  2026-09-01 is left out: two cities have no complete book.
- Forecast: the GFS day-ahead maximum at each city's airport, calibrated by Gaussian EMOS on the
  365 days that end two days before the target.
- Market probability: each bucket's mid price divided by the sum of the mids, from the last book
  known when the forecast is assumed to be known.
- Score: the Brier score summed over an event's buckets, averaged over cities on each date.
- One test: Diebold-Mariano on the per-date differences, two-sided, Newey-West with 3
  lags and the small-sample correction.

### Result

![Brier score of the market, the calibrated forecast and climatology, and the difference between forecast and market with its 95% interval](figures/market_comparison.png)

| | Market | Calibrated forecast | Climatology |
|---|---|---|---|
| Brier score | 0.621 | 0.760 | 1.018 |
| Log score (floor 0.001) | 1.167 | 1.571 | 2.626 |

Forecast minus market: +0.139, 95% interval 0.084 to 0.194, t = 5.07, p < 0.001.

The row of the plan's table that applies is **Interval above zero**:

> On these 52 dates the normalised mid prices had a lower Brier score than this forecast. Not evidence that prices are efficient, or that no forecast could do better.

Secondary, never used to overrule the test: a whole-date bootstrap interval of 0.090 to 0.185 for
the same difference, and a log score difference of +0.404 (bootstrap interval 0.302 to 0.512).

**Could this much data tell?** With this run's standard error, the smallest difference that
52 dates would detect with 80% power is 0.078. The gap found,
0.139, is larger than that. A difference much smaller than 0.078 would probably have been
missed. This figure uses the run's own standard error, so it describes the data's resolution and
is not an independent power calculation.

### Descriptive results, with no test

**Margin in the prices.** On the 156 test events the mean sum of an event's mid prices
minus one is 0.027.

**Five-contract rule.** Buy 5 contracts of every bucket whose forecast probability
exceeds the cost, walking the real ask ladder and paying the recorded fee:
826 entries, 27 wins, 0 dates without an entry. Hit rate
0.0327 minus price 0.0376 minus fee 0.0016 is -0.0065 per contract
(whole-date bootstrap interval -0.0165 to 0.0045). The interval includes zero; this is not a test.

**Cost of filling.** Over 1,727 books, one per bucket:

| Spent on one bucket | Books that fill within 10 levels | Above best ask, books filled | Above best ask, same books at every stake |
|---|---|---|---|
| $10 | 88.8% | 0.0077 | 0.0016 |
| $50 | 33.8% | 0.0219 | 0.0051 |
| $100 | 24.6% | 0.0205 | 0.0062 |
| $500 | 4.6% | 0.0230 | 0.0147 |
| $1,000 | 1.6% | 0.0208 | 0.0208 |

Prices are per contract, where 1 is certainty. The third column's set of books shrinks as the stake
grows. The fourth holds it fixed at the books that fill the largest stake, a small set.

**Stale quotes.** Mean absolute difference between a quote some hours old and the quote at the
decision, in price units (1 is certainty):

| Quote age (hours) | Quotes | Mid error | Ask error |
|---|---|---|---|
| 1 | 1,694 | 0.0108 | 0.0117 |
| 2 | 1,715 | 0.0162 | 0.0171 |
| 3 | 1,705 | 0.0181 | 0.0189 |
| 4 | 1,705 | 0.0195 | 0.0205 |
| 5 | 1,713 | 0.0208 | 0.0217 |
| 6 | 1,705 | 0.0225 | 0.0235 |
| 7 | 1,694 | 0.0240 | 0.0251 |
| 8 | 1,694 | 0.0264 | 0.0274 |
| 9 | 1,672 | 0.0272 | 0.0282 |
| 10 | 1,661 | 0.0285 | 0.0295 |
| 11 | 1,691 | 0.0293 | 0.0303 |
| 12 | 1,672 | 0.0291 | 0.0303 |

![Fill cost above the best ask by stake, and the error of an old quote by age](figures/execution.png)

**Kelly stakes.** At 0.1 of full Kelly, sizing an event's buckets jointly stakes
4.5% of bankroll per event on average (6.5 positions), against
3.4% (5.3 positions) one bucket at a time. The joint stakes are
larger because exclusive buckets hedge each other. One tenth of the full-Kelly solution limits
exposure; it is not itself optimal. These are stakes only: no profit is computed.

**Removing the margin.** Two ways to turn the mid prices of a bucket set into probabilities,
dividing by their sum and the power method, on the decision books of every complete event. No
forecast or outcome is involved, and neither is claimed to be right.

| Events | Buckets | Mean sum of mids minus one | Mean absolute difference | Largest difference |
|---|---|---|---|---|
| 157 | 1,727 | 0.0270 | 0.0015 | 0.0204 |

## 2. Forecast skill

Daily maximum at LaGuardia, O'Hare and London City, from public METAR reports. Three Gaussian
forecasts are fitted on a rolling 365-day window, each reading only rows known when the day-ahead
forecast is: climatology, the raw GFS value with its own error spread, and EMOS. Scores are CRPS
divided by the climatological spread, averaged over cities per date. Out of sample, 2024-10-01
to 2026-08-23 (692 dates, 2,076 city-days):

| | Climatology | Raw GFS | EMOS |
|---|---|---|---|
| Known at the time | 0.623 | 0.226 | 0.203 |
| With deliberate look-ahead | 0.623 | 0.168 | 0.145 |

EMOS improves on raw GFS by 10.3% and on climatology by 67.5%. The one test,
Diebold-Mariano of EMOS against raw GFS (6 lags, small-sample correction), gives
statistic -6.18, p < 0.001; the difference in mean score is -0.023 (95% Newey-West
interval -0.031 to -0.016; date bootstrap -0.028 to -0.019).

Added after the fact, as a robustness check: with 30 Newey-West lags instead of
6, the 95% interval of the difference is -0.035 to -0.011.

An earlier version scored against NOAA daily records, with Heathrow for London, and found 15.8%
over raw GFS; the truth now comes from the airports the markets settle on. So this test is
a repeat on largely the same dates as the earlier version, not a blind one.

![Standardised CRPS of climatology, raw GFS and EMOS, each forecast beside its run with deliberate look-ahead](figures/forecast_skill.png)

**What a look-ahead bug would have claimed.** The second run replaces the day-ahead forecast with
the same-day version, which is not available when the decision is taken. On the same city-days it
appears to lower raw GFS's score by 25.5% and EMOS's by 28.3%. This is false skill.

**Publication delay.** The time a forecast could be had is assumed. Its one measured part is how
long NOAA's own file took to appear, which is a lower bound: the forecasts here come through
Open-Meteo, whose extra delay is not measured.

| Cycles | Median delay (h) | 95th percentile (h) | Largest (h) | Over the assumed 6 h |
|---|---|---|---|---|
| 4,448 | 3.70 | 3.96 | 7.47 | 3 |

## 3. What counts as evidence

The design of this part was fixed in
[`studies/resampling.py`](../src/weather_pm_quant/studies/resampling.py) before any of its
statistics was computed. It uses the forecast errors of the three airports, 2023-10-01 to
2026-08-23 (3,108 city-days), and no market data.

**Shuffle the unit that was assigned.** One row per city, date and temperature threshold
(15,540 rows on 1,037 dates). Half of the dates, or half of the 150 weeks, are
put in one arm at random, so there is no effect to find. Over 400 assignments and
99 rearrangements each, the share of tests with p <= 0.05 was:

| Assigned | Shuffled | Rejections (95% Wilson) |
|---|---|---|
| dates | rows | 15.2% (12.1% to 19.1%) |
| dates | dates | 4.0% (2.5% to 6.4%) |
| weeks | dates | 32.5% (28.1% to 37.2%) |
| weeks | weeks | 6.2% (4.3% to 9.1%) |

Shuffling the assigned unit holds its level by construction; the findings are the two rows where
it is not what is shuffled. The intervals cover the random assignment only: the weather is fixed.

![Share of placebo tests that reject, by the unit assigned and the unit shuffled](figures/false_positives.png)

**Detection by length.** The per-date difference between EMOS and raw GFS scores, tested in every
block of consecutive scored dates of a given length:

| Consecutive dates | Share of blocks that reject | Blocks | Non-overlapping blocks |
|---|---|---|---|
| 60 | 59% | 633 | 11 |
| 120 | 85% | 573 | 5 |
| 250 | 93% | 443 | 2 |
| 500 | 100% | 193 | 1 |

Blocks overlap, so the shares have no interval, and the longest length has one non-overlapping
block. The gain changes over time, so this is not the power for a fixed effect.

![Share of blocks of consecutive dates in which the test rejects, by block length](figures/detection_by_length.png)

**Weekday family.** Does the forecast error at an airport differ on one weekday from the other six?
There is no reason it should. 21 tests: 1 with raw p <= 0.05, 0 after
Benjamini-Hochberg, 0 after Holm. A broader weekday family had been explored on related
data while choosing data for this repository, so these are not a first look. All tests are listed
[at the end](#weekday-tests).

## Limitations

- The market test has 52 dates, one season and three cities. With so few dates a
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

| City | Weekday | Error minus other days (C) | p | BH | Holm |
|---|---|---|---|---|---|
| Chicago | Monday | +0.02 | 0.901 | - | - |
| Chicago | Tuesday | +0.08 | 0.581 | - | - |
| Chicago | Wednesday | +0.07 | 0.625 | - | - |
| Chicago | Thursday | +0.05 | 0.695 | - | - |
| Chicago | Friday | -0.18 | 0.188 | - | - |
| Chicago | Saturday | -0.03 | 0.814 | - | - |
| Chicago | Sunday | -0.00 | 0.975 | - | - |
| London | Monday | -0.22 | 0.043 | - | - |
| London | Tuesday | +0.11 | 0.287 | - | - |
| London | Wednesday | -0.06 | 0.600 | - | - |
| London | Thursday | -0.01 | 0.909 | - | - |
| London | Friday | +0.15 | 0.121 | - | - |
| London | Saturday | -0.00 | 0.982 | - | - |
| London | Sunday | +0.03 | 0.738 | - | - |
| New York | Monday | -0.03 | 0.794 | - | - |
| New York | Tuesday | +0.02 | 0.846 | - | - |
| New York | Wednesday | +0.08 | 0.523 | - | - |
| New York | Thursday | -0.04 | 0.768 | - | - |
| New York | Friday | -0.06 | 0.571 | - | - |
| New York | Saturday | +0.21 | 0.087 | - | - |
| New York | Sunday | -0.19 | 0.161 | - | - |
