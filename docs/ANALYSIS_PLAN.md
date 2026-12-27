# Analysis plan: a public forecast against Polymarket prices

Written before the first run of this comparison. The result is published whichever way it falls. The
plan is self-declared: the time it was pushed to GitHub is the only outside record. Later changes
are added at the end with a date and a reason, and anything they change is exploratory.

This plan is published before the data and code it describes. Files named here that are not in the
repository yet will be published with the result; their hashes are at the end.

## Question

Does a simple public forecast of the daily maximum temperature predict the settled bucket better
than the market's own prices do when that forecast becomes available?

- **Null:** the mean score difference, forecast minus market, is zero.
- **Alternative (two-sided):** it is not zero. A negative difference favours the forecast.

## Data

- **Market:** Polymarket daily-maximum events for New York, Chicago and London, target dates
  2026-08-24 to 2026-10-15: 53 dates, 159 events, 11 buckets each (`data/sample/polymarket/`). The
  three cities are those of the repository's original forecast study. The window lies in a period
  with one settlement source for all three cities. The order books come from the author's own
  archive of the public feed and cannot be downloaded again. The window's end was fixed from
  settlements and station readings, not from any forecast score. Some forecasts had already been
  scored on part of this window; see "Already seen".
- **Outcome:** the bucket that the venue settled.
- **Decision time:** when the public forecast for the target date is assumed known
  (`docs/sources.md`): 00:00 UTC on the target date for London, 06:00 UTC for New York and Chicago.
  Prices are the last book known at or before that time. The market may use newer information than
  this forecast: a later GFS run, other models and station reports. The test compares one fixed
  public forecast with prices, not two forecasters with equal information. The 6-hour publication
  delay is assumed.
- **Forecast:** the day-ahead GFS daily maximum at LaGuardia (KLGA), O'Hare (KORD) and London City
  (EGLC), from `data/sample/openmeteo_airport_dayahead_tmax.parquet`. The same-day file beside it
  holds later information and is not used here. A row belongs to the airport's local calendar day.
- **Calibration:** Gaussian EMOS, `N(a + b x, c)` with constant variance, fitted by minimum CRPS
  (`fit_emos`) for each city and target date, in degrees Celsius, on days t-366 to t-2. All 365
  training days are present for every target. A fit that does not converge stops the run. Mean and
  spread are then converted to the market's unit without rounding. No setting is tuned on market
  data.
- **Training truth:** the daily maximum of public METAR reports at the same airports, from
  `data/sample/metar_tmax.parquet`, prepared outside this repository and committed as values only.
- **Climatology:** mean and standard deviation of the training days within 15 calendar days of the
  target's day of year. Shown for scale only.

## Estimand and score

For each event, the Brier score summed over its 11 buckets, `sum_k (p_k - y_k)^2`.

- **Forecast probability** of a bucket from `lo` to `hi` whole degrees: `F(hi + 0.5) - F(lo - 0.5)`
  in the market's unit, with open tails (`markets/settlement.py`).
- **Market probability:** the mid price divided by the sum of the event's mids. A missing bid counts
  as 0.
- **Estimand:** the mean over dates of (EMOS minus market), after averaging the three cities on each
  date.

## The one test

Diebold-Mariano on the per-date differences, two-sided at 5%, with Newey-West variance (lag `floor(4
(n/100)^(2/9))`, which is 3 at n = 52) and the Harvey-Leybourne-Newbold correction. Its p-value and
95% interval decide. The correction uses horizon 1 and a t distribution with 51 degrees of freedom.
The 52 dates are treated as consecutive, although 2026-09-01 is missing. The unit of evidence is the
date: cities on one date move together. There is one test, so no multiplicity correction applies.

Secondary, and never used to overrule the test: a whole-date bootstrap interval, and the log score
with probabilities floored at 0.001. Bootstrap intervals are 95% percentile intervals (2,000
resamples, seed 20261227). They treat dates as independent, so they are probably too narrow.

## Exclusions and missing data

- An event counts only if all 11 buckets have a book from the hour before the decision. This leaves
  out New York and Chicago on 2026-09-01.
- The test uses dates on which all three cities count: 52 dates, 156 events.
- On the test dates, 714 of 1,716 buckets (42%) have no bid, so their mid is half the ask. Every
  bucket has an ask.
- No forecast or training day is missing. If one were, the run would stop.

## What the test can detect

The smallest difference found with 80% power is about 2.9 standard errors. For example, if the
per-date difference has a standard deviation of 0.10, that is about 0.04 with independent dates, and
about 0.07 if neighbouring dates are as dependent as in the forecast skill study. The standard
deviation is an assumption, not an estimate from these data. A small real difference is therefore
likely to be missed, so a null result means "cannot tell from 52 dates", not "equally good". If
prices already reflect public forecasts, the true difference may well be smaller than 0.04.

With so few dates, a Newey-West test rejects a true null more often than its nominal 5%, and more so
when neighbouring dates are dependent. A p-value between 0.01 and 0.05 will therefore be called weak
evidence.

## What will be concluded

| Result | Conclusion |
|---|---|
| Interval below zero | On these 52 dates this forecast had a lower Brier score than the normalised mid prices. Not evidence of a profit |
| Interval includes zero | Cannot tell. The interval shows which differences remain possible |
| Interval above zero | On these 52 dates the normalised mid prices had a lower Brier score than this forecast. Not evidence that prices are efficient, or that no forecast could do better |

All three cover three cities in one late summer and autumn.

## Descriptive results, with no test

- **Five-contract rule:** at the decision, buy 5 contracts (the venue's minimum) of every bucket
  whose EMOS probability exceeds the cost per contract, walking the real ask ladder and paying the
  fee recorded at the time, `0.05 p (1 - p)`. Reported: entries, wins, dates with no entry, and hit
  rate minus price minus fee, pooled, with a whole-date bootstrap interval. No other rule, threshold
  or subgroup is tried.
- **Order books:** the sum of the mids minus one; the average fill price above the best ask when
  spending 10, 50, 100, 500 and 1,000 dollars; the error from using a quote 1 to 12 hours old.
- **Kelly:** stakes from EMOS probabilities at one tenth of full Kelly, sized jointly over an
  event's buckets and one bucket at a time. Stakes only; no profit is computed.

The five-contract rule, Kelly stakes and mean overround use the 156 test events; fill cost and quote
age use all 157 complete events. Ladders stop at 10 levels. Kelly uses the best ask plus fee and
ignores depth. The five-contract interval is not a test, and is omitted if any resample has no
entry. There is no breakdown by city, price level or date.

## Already seen

- The author researches and trades prediction markets, this venue included, and has seen prices and
  settlements from this period in that separate work. The author has probably evaluated public
  forecasts over this period there too. **So this test is not blind for the author.** To the
  author's knowledge no choice here was based on that work, but a reader cannot check this.

While the data for this repository were being chosen, before this plan:

- Climatology was scored against Polymarket prices for New York and Chicago in November 2026, and
  the average gap from buying every bucket, and Kelly stakes, were computed on November books.
  November is not used here.
- For the window used here, coverage, spreads, missing bids, depth, quote ages and settlements were
  looked at, and station readings were compared with settled buckets.
- In this repository's work, no forecast (EMOS, raw GFS or climatology) has been compared with a
  market price or settled bucket on this window.
- The forecast skill study had already scored EMOS, raw GFS and climatology against temperature up
  to 2026-09-30, which overlaps this window, with a different London station. EMOS did best. A newer
  version at these three airports stops at 2026-08-23, the day before this window.

## Running it

`python -m weather_pm_quant.studies.market_comparison`

The command takes no forecast as input: it builds the one described above. It refuses to run unless
this file is committed and unchanged, and it writes this file's commit, the forecast's hash and the
input hashes into the result. If a bug forces a second run, both results are reported.

The values below were taken before the run. They let a reader check that the published files are the
ones fixed here; they cannot show that nobody ran the test earlier. The source tree covers all the
study's code: `git rev-parse <result-commit>:src/weather_pm_quant` must print the value below. A
different SciPy build may change the forecast hash slightly.

| File | Hash (SHA-256 unless marked) |
|---|---|
| `data/sample/polymarket/events.parquet` | `131cad3e70bf6ac985ed5b2e92ceaeec1a7bc11e26b54f23613c538545bf69a4` |
| `data/sample/polymarket/decision_books.parquet` | `08fd74529213986c727e31ba1382e50fc0c75395a2d2fd7fb086be3648901bdd` |
| `data/sample/polymarket/hourly_top.parquet` | `c01979288a7a6acaa054492164a51d414e2b875a56d2b16ab5e40b2cd7c8bb1b` |
| `data/sample/openmeteo_airport_dayahead_tmax.parquet` | `9b671b8faa2360579365b58beda14db6339f57a3002b1236eba647a160f69596` |
| `data/sample/metar_tmax.parquet` | `e96946406e2114aa6454940ed7118ba4bd778ee7794fcefecd44982391be2581` |
| `src/weather_pm_quant/studies/market_comparison.py` | `3d83a788a2de38fc634d746ba25039c2ba228785e937fde35e818d052b132978` |
| `src/weather_pm_quant/studies/public_forecast.py` | `f238c4d31d73936a61797b228a03b4a9e779e17fb504b45e92d1510b1856d82a` |
| the 318 forecasts (`frame_sha256`) | `0641a5dde6da8f34b32a75f4147c3563f3b555db1c29bf64bb8d48bde0254882` |
| all of `src/weather_pm_quant` (git tree) | `ee7bdc7b10f3d86c7a16461a3663d0e5dce47df4` |
| `uv.lock` (git blob) | `be5a1239dabefcfca9f873120a74c7233d44b24f` |
