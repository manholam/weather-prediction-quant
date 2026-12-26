# Validating a temperature-market backtest against known truth

This report walks through the machinery in the repository and the numbers it produces. Every figure
in the text is filled in from `reports/forecast_skill.json`, `reports/backtest.json` and
`reports/companion.json` when `make demo` regenerates this file.

The thesis is that a research pipeline should be validated where the answer is known before it is
trusted where it is not. Two parts follow from that:

1. **Forecast skill** is measured on real data: NOAA station observations against a public numerical
   weather prediction (NWP) product, out of sample, with one pre-specified significance test
   (fixed before the run; self-declared, no external registry).
2. **Market logic** (de-vigging, implied distributions, causal replay, fills, sizing, edge
   detection) is measured on simulated order books in which the true probabilities and the size of
   any planted edge are known, so each component has an answer to be checked against.

## Summary

- Out of sample over <<n_dates>> dates and three cities (London proxied by Heathrow), Gaussian EMOS
  lowers the pooled standardised CRPS to <<crps_emos>> from <<crps_raw>> for the uncorrected raw
  NWP forecast (no bias or spread calibration) and <<crps_clim>> for climatology: a relative skill
  (CRPSS) of <<crpss_raw>>% against raw NWP and <<crpss_clim>>% against climatology. The
  pre-specified Diebold-Mariano test of EMOS against raw NWP
  (fixed before the run; self-declared, no external registry) gives statistic <<dm_stat>>,
  Newey-West variance (<<dm_lags>> lags) with the Harvey-Leybourne-Newbold correction; 95% HAC
  interval for the mean difference <<dm_ci_lo>> to <<dm_ci_hi>> (EMOS minus raw). Dates are serially
  dependent, so the p-value (<<dm_p>>) is asymptotic and indicative only.
- The as-of guard removes a planted look-ahead leak. The negative control comes first: on null
  data (no edge in the books) the guarded replay earns <<pct_null_guarded_mid>>% of the daily
  bankroll per day at the midpoint (<<fills_null_guarded_mid>> fills, t = <<t_null_guarded_mid>>)
  and does not trade at the touch. As an illustration only, a replay that reads a same-day
  revision through a date-only join earns a spurious profit on the same books; its size depends on
  the weight given to the leak.
- With an edge of <<planted_delta>> forecast sigmas the harness recovers <<rec_planted>>
  (95% interval <<rec_planted_lo>> to <<rec_planted_hi>>). On null data the test rejects in
  <<fpr_pct>>% of simulations at a nominal 5%, and 80% power takes about <<power_mc_1>> simulated
  days at <<power_d_1>> sigma against <<power_ex_1>> from the exact noncentral-t calculation.

![Cumulative PnL, leaky versus guarded replay](figures/leak_vs_guard.png)

## 1. Data

Truth is the NOAA GHCN-Daily maximum temperature (TMAX) for New York (LaGuardia), Chicago
(O'Hare) and London (Heathrow as a proxy, see Limitations). Stations are each city's principal
airport station where GHCN-D has a record. Forecasts are the GFS day-ahead value from the
Open-Meteo Previous-Runs API: hourly `temperature_2m_previous_day1` reduced to the maximum over the
station's local calendar day, one fixed lead. The committed sample covers 2023-10-01 to 2026-09-30.
Every row carries a `known_at` time, and the store answers as-of queries with a DuckDB
`ASOF JOIN`, so a query at time $T$ cannot return a row published after $T$. A Hypothesis property
test injects rows with future `known_at` and checks that they never appear. The studies in this
report do not read through the store: the skill study reads the sample's Parquet files and relies on
its two-day training cut-off (section 2), and the guarded replay relies on its own feed, filled in
`known_at` order (section 4). Sources, stations and licences are in `docs/sources.md`.

## 2. Forecast skill

Three Gaussian models predict the daily maximum $Y$:

| Model | Predictive distribution |
|---|---|
| Climatology | $N(\mu_{\text{clim}}, \sigma_{\text{clim}}^2)$ from the days within 15 days (circular) of the target date in the training window |
| Raw NWP | $N(x, s^2)$, with $x$ the GFS value and $s$ the root-mean-square error of $x$ over the training window |
| Gaussian EMOS | $N(a + b\,x,\ c)$ with $a, b, c$ fitted by minimum mean CRPS (Gneiting et al. 2005) |

For a normal forecast the CRPS has a closed form, with $z = (y - \mu)/\sigma$:

$$\mathrm{CRPS}\bigl(N(\mu,\sigma^2), y\bigr) = \sigma\Bigl[z\bigl(2\Phi(z) - 1\bigr) + 2\varphi(z) - \tfrac{1}{\sqrt{\pi}}\Bigr],$$

which the tests check against numerical integration of the definition, and the EMOS fit uses it
with an analytic gradient. Each model is refitted for every target day on the trailing 365 days that
end two days before it (the previous day's observation is not yet published when the day-ahead
forecast is issued), and only the target day is scored. The run fails if any EMOS fit does not
converge. Scores are divided by the climatological standard deviation of the same day and window,
so the cities share one unit-free scale (the same forecast in degrees C or F scores identically),
and are averaged over cities for each date.

![Pooled standardised CRPS, and the paired EMOS minus raw difference with its Newey-West interval](figures/forecast_skill.png)

| Model | Pooled standardised CRPS (lower is better) |
|---|---|
| Climatology | <<crps_clim>> |
| Raw NWP | <<crps_raw>> |
| Gaussian EMOS | <<crps_emos>> |

The raw NWP baseline is uncorrected: it has no bias or spread calibration beyond the scale $s$.
Relative skill is $\mathrm{CRPSS} = 1 - \mathrm{CRPS}_{\text{EMOS}} / \mathrm{CRPS}_{\text{raw}}$,
<<crpss_raw>>% against raw NWP and <<crpss_clim>>% against climatology.

Scored period: <<first_date>> to <<last_date>>, <<n_dates>> dates and <<n_city_days>> city-days.

For scale: a perfectly calibrated Gaussian climatology has expected CRPS $\sigma/\sqrt{\pi}$, which
is $1/\sqrt{\pi} \approx 0.564$ in this standardised unit, so the trailing-window climatology
(<<crps_clim>>) is a reasonable baseline rather than a straw man.

The one pre-specified test (fixed before the run; self-declared, no external registry) compares EMOS
with raw NWP on the per-date pooled series. EMOS lowers the mean loss by <<dm_diff_abs>>:
statistic <<dm_stat>>, Newey-West variance (<<dm_lags>> lags) with the Harvey-Leybourne-Newbold
correction; 95% HAC interval for the mean difference <<dm_ci_lo>> to <<dm_ci_hi>> (EMOS minus raw).
Dates are serially dependent, so the p-value (<<dm_p>>) is asymptotic and indicative only.

With $d_t$ the daily loss difference (EMOS minus raw), the Diebold-Mariano statistic is
$\bar d / \sqrt{\widehat{V}/n}$, with $\widehat{V}$ the Newey-West long-run variance of $d_t$ (lag rule
$\lfloor 4 (n/100)^{2/9} \rfloor$) and the Harvey-Leybourne-Newbold small-sample correction,
compared with a Student-$t$ distribution. The interval uses the same lags and small-sample scaling
with a Student-$t$ quantile. A date-clustered bootstrap (<<n_boot_skill>> resamples) resamples
dates independently and so ignores serial correlation of the daily differences; its interval
(<<dm_boot_lo>> to <<dm_boot_hi>>) is about <<dm_boot_narrower_pct>>% narrower, and is kept in
`reports/forecast_skill.json` only as a comparison.

## 3. Market machinery

**Bucket grid.** A market splits the temperature line into half-open buckets with an open tail at
each end, so every outcome falls in exactly one bucket. The simulated books use ten 1 degree C
buckets plus two tails.

**De-vig.** Quoted bucket prices $q_i$ sum to more than one. Two methods turn them into
probabilities: multiplicative, $p_i = q_i / \sum_j q_j$, and power, $p_i = q_i^k$ with $k$ solving
$\sum_i q_i^k = 1$. Each is judged only by round-trip recovery of known probabilities on
hand-built textbook books (a book inflated multiplicatively for the first, $q = p^{1/k}$ for the
second); both recover the truth to 1e-9. No claim is made about which method fits a real venue.

**Implied distribution.** The de-vigged probabilities give an implied mean and standard
deviation. On the simulated books the implied mean sits at the planted shift above the forecast
to within 0.005 sigma.

**Simulated books.** The generator draws a forecast, a calibrated outcome ($Y = m + \varepsilon$,
$\varepsilon \sim N(0, \sigma^2)$, $\sigma = 2$ degrees C) and a market distribution
$N(m + \delta\sigma, \sigma^2)$, so the planted edge $\delta$ is a constant additive shift of the
market mean in forecast sigmas and nothing else varies with time or price. Bucket mids are inflated
by an overround of 0.05; quotes are the mid plus and minus a 0.01 half-spread, rounded to a 0.01
tick, with 100 contracts at each touch. These parameters are hand-picked round numbers.

## 4. Backtest: how a naive replay is fooled

The replay merges forecast rows, book snapshots and observations into one stream ordered by
`known_at`. The strategy is identical in both modes; they differ only in what the forecast feed
holds when a snapshot arrives.

- **Guarded:** the feed is filled event by event, so no row is visible before its `known_at`.
- **Leaky:** the feed is pre-loaded with every row, as a join on the target date alone would be. It
  then reads a same-day nowcast (known at 12:00 UTC on the target day, after the day-ahead book
  snapshot) that is partly informed by the outcome:
  $\text{revised} = \text{forecast} + w\,(\text{outcome} - \text{forecast})$ with $w = <<revision_weight>>$.

For each bucket the strategy buys or sells YES, whichever has the larger edge, if the model
probability beats the effective cost by at least 0.01 after a 2% fee on notional. The size is
quarter Kelly for a binary contract; buying at cost $c$ with probability $p$,

$$f^{*} = \frac{p - c}{1 - c},$$

capped by the level-1 size and by a fixed daily bankroll of <<bankroll_note>> (not compounded, so
days are independent). Fills are at the midpoint or at the touch. Mean daily PnL over
<<replay_days>> days, in percent of the daily bankroll:

| Replay | Fills | No edge, mean daily PnL (95% date-bootstrap interval) | Planted edge, mean daily PnL |
|---|---|---|---|
| Leaky, at the touch | <<fills_null_leaky_cross>> | <<pct_null_leaky_cross>> (<<pct_ci_lo_null_leaky_cross>> to <<pct_ci_hi_null_leaky_cross>>) | <<pct_planted_leaky_cross>> |
| Leaky, at the midpoint | <<fills_null_leaky_mid>> | <<pct_null_leaky_mid>> (<<pct_ci_lo_null_leaky_mid>> to <<pct_ci_hi_null_leaky_mid>>) | <<pct_planted_leaky_mid>> |
| Guarded, at the touch | <<fills_null_guarded_cross>> | <<pct_null_guarded_cross>> | <<pct_planted_guarded_cross>> |
| Guarded, at the midpoint | <<fills_null_guarded_mid>> | <<pct_null_guarded_mid>> (<<pct_ci_lo_null_guarded_mid>> to <<pct_ci_hi_null_guarded_mid>>) | <<pct_planted_guarded_mid>> |

With no edge the guarded replay at the touch does not trade: the model equals the un-inflated
book, so its disagreement with the quotes never exceeds spread plus fee, and its PnL is exactly
zero. At the midpoint it makes <<fills_null_guarded_mid>> small trades with a mean of
<<pct_null_guarded_mid>>% per day (t = <<t_null_guarded_mid>>), indistinguishable from zero: this
negative control is the result. The leaky replay earns a steady profit from information it could
not have had, but the leak is constructed and the profit is an illustration only; its size is a
function of the nowcast weight $w$ and of the simulated books, not an estimate of anything real. What
the comparison shows is that the as-of guard removes the planted leak. With a planted edge the guarded replay earns a genuine but smaller profit on the
simulated books (<<pct_planted_guarded_cross>>% per day at the touch, t = <<t_planted_guarded_cross>>).

## 5. Edge recovery, false positives and power

Per day, $z_t = (\text{implied mean}_t - Y_t)/\sigma$ has mean $\delta$ and unit standard
deviation when the forecast is calibrated. The detection test is a one-sided one-sample $t$-test
of $E[z] \le 0$ at $\alpha = 0.05$. This statistic is used rather than strategy PnL because the
guarded strategy's PnL under the null is identically zero, which leaves a PnL test with nothing to
reject.

- **Recovery.** With $\delta = <<planted_delta>>$ over <<replay_days>> days the estimate is
  <<rec_planted>> (bootstrap 95% interval <<rec_planted_lo>> to <<rec_planted_hi>>); with
  $\delta = 0$ it is <<rec_null>> (<<rec_null_lo>> to <<rec_null_hi>>). The outcome-free book-level
  shift (implied mean minus forecast) is <<book_planted>> and <<book_null>>.
- **False-positive rate.** In <<fpr_seeds>> null simulations of <<fpr_days>> days the test rejects
  in <<fpr_pct>>% (exact 95% interval <<fpr_lo>>% to <<fpr_hi>>%), consistent with the nominal 5%.
- **Power curve.** From <<power_seeds>> simulated histories per edge size, nested windows give the
  power at every sample length. The test is a one-sided $t$-test, so the comparator is the exact
  noncentral-$t$ power with $n - 1$ degrees of freedom and non-centrality $\delta\sqrt{n}$
  (smallest whole number of days reaching 80%); the normal approximation
  $\bigl((z_{\alpha} + z_{0.8})/\delta\bigr)^2$ ignores the estimated standard deviation and is
  shown for reference. Days to 80% power:

<<power_table>>

![Power of the edge test against days observed](figures/power_curve.png)

The simulated power at 80% has a binomial Monte Carlo standard error of
$\sqrt{0.8 \cdot 0.2 / <<power_seeds>>}$ = <<power_se_pp>> percentage points, which converts to the
days shown in the table through the slope of the power curve (<<power_se_0>> days at
<<power_d_0>> sigma, <<power_se_1>> at <<power_d_1>>, <<power_se_2>> at <<power_d_2>>,
<<power_se_3>> at <<power_d_3>>). The simulated values sit
below the exact requirement in every row (by <<power_gap_0>>, <<power_gap_1>>, <<power_gap_2>>
and <<power_gap_3>> days). Each gap is within about two Monte Carlo standard errors, so noise
alone could produce it; that all four lie on the same side fits a known mechanism: the first-crossing
rule reports the first sample length at which a noisy, nested-window curve reaches 0.80, which is
biased early because the curve can touch 0.80 on an upward fluctuation, and the 300 nested windows
within a history are strongly correlated, so wiggles in the curve are not independent features.
The simulation is a check on the size and power of the implemented test; agreement with the
exact calculation is the point, not new information. The interactive version of these grids is
`site/index.html`.

## 6. Companion demos for the paper

Synthetic demonstrations that accompany the working paper *Edge or Noise at Small n*. Each
subsection below states its method and the planted truth, then the result, with intervals for its
headline quantities.

### 6.1 Screening many cells: BH, a max-statistic hurdle and a Wilson floor

**Method.** Each cell has $n$ entries (uniform on 200 to 600) at one ask $a$ (uniform on 0.2 to
0.8) with fee $f = 0.02a$. With $g = y - a - f$ per entry, the cell statistic is
$t = \bar g / (s_g / \sqrt n)$, with a two-sided normal p-value. Four filters are applied
cumulatively: $p < 0.05$; Benjamini-Hochberg at $q = 0.10$; $t > \sqrt{2 \ln M}$; and a Wilson
95% lower bound on the hit rate above $a + f$. Entries are independent by construction here, so
neither $t$ nor the Wilson bound is clustered; entries that share a date would need that.

**Planted truth.** Of $M$ = <<mult_m>> cells, <<mult_null>> are null (hit probability $a + f$) and
<<mult_planted>> hit 0.10 more often than that.

**Result**, means over <<mult_reps>> independently seeded screens:

| Filter (cumulative) | Null cells passing | Planted cells kept | Screens with any null pass |
|---|---|---|---|
| raw p < 0.05 | <<mult_null_raw>> | <<mult_planted_raw>> | <<mult_fwer_raw>> |
| + BH | <<mult_null_bh>> | <<mult_planted_bh>> | <<mult_fwer_bh>> |
| + hurdle, t > 0 | <<mult_null_hurdle>> | <<mult_planted_hurdle>> | <<mult_fwer_hurdle>> |
| + Wilson floor | <<mult_null_wilson>> | <<mult_planted_wilson>> | <<mult_fwer_wilson>> |

After all four filters the share of screens with at least one null pass is <<mult_fwer_wilson>>
(95% Wilson interval <<mult_final_lo>> to <<mult_final_hi>>), and the mean number of planted cells
kept is <<mult_planted_wilson>> of <<mult_planted>> (95% Monte Carlo interval <<mult_kept_lo>> to
<<mult_kept_hi>>).

**Marginal effects.** In these screens the hurdle does the final filtering, at the price of some
real cells. The Wilson floor removes nothing after it: its lower bound clears $a + f$ exactly when
the score statistic $(\hat p - a - f) / \sqrt{(a + f)(1 - a - f) / n}$, with $\hat p$ the hit
rate, exceeds 1.96, which at these $n$ and prices is far weaker than $t$ > <<mult_hurdle>>. BH is
also redundant once the hurdle applies, and matters here only as an intermediate stage: with three
or more rejections, which the planted cells normally supply, its p-value cutoff lies above the
p-value at the hurdle.

The hurdle $\sqrt{2 \ln M}$ = <<mult_hurdle>> is the leading-order (asymptotic) size of the largest
of $M$ noise statistics, not a 5% test. For independent standard normals the chance that any $|z|$ exceeds
it is <<mult_fwer>> analytically and <<mult_fwer_emp>> in <<mult_max_reps>> simulated draws (95%
Wilson interval <<mult_fwer_emp_lo>> to <<mult_fwer_emp_hi>>). That figure is two-sided over all
$M$ cells. The table's false-pass columns count null cells only, and its last two rows also require
$t > 0$ (the first two are two-sided), so those rows are a different quantity. Cell $t$ statistics are studentised
binomial counts, not normals, and exceed the hurdle more often than normal theory predicts. This
heavier tail lifts the chance of any null pass in the last two rows above the normal-theory value. The Bonferroni threshold for a 5%
family-wise level, $|t|$ > <<mult_bonf>>, rests on normal theory too and is likewise nominal.

![Mean null and planted cells passing each cumulative filter](figures/multiplicity.png)

### 6.2 Skill against the market and walk-forward recalibration

**Method.** With model probability $p$, market probability $\hat q$ and outcome $y$, the per-leg
Brier gain of $p$ over $\hat q$ is $(\hat q - y)^2 - (p - y)^2$, with mean $\Delta BS$, and the skill
score against the market is $1 - \sum (p - y)^2 / \sum (\hat q - y)^2$; positive values favour $p$.
$\hat q$ is the panel's margin-free market probability, never the ask (the ask adds a half-spread to
it and rounds to a tick). The reliability slope is $b$ in
$\mathrm{logit}\,P(y=1) = a + b\,\mathrm{logit}\,p$; calibrated probabilities have $a = 0$ and
$b = 1$. The recalibrated blend is the logistic regression of $y$ on $\mathrm{logit}\,p$ and
$\mathrm{logit}\,\hat q$, and the recalibrated market the one on $\mathrm{logit}\,\hat q$ alone. Both
are refitted every <<ms_refit>> days on an expanding window of legs settled at least <<ms_purge>>
days before the refit date (a filter on the settlement date, not the leg's own date), with at least
<<ms_min_train>> training legs, and are applied to legs dated from the refit date up to the next one.

**Planted truth.** The market observes a logit $m$; the outcome has probability
$\sigma(m + u)$. The model reports $\sigma(<<ms_overconf>>\,(m + u + e))$ with noise $e$, so it is
overconfident by construction. In the planted panel $u$ has standard deviation <<ms_info_sd>>:
information the model sees and the market does not. In the null panel $u = 0$, so the market
probability is the true probability and no forecast built from these inputs and past outcomes has a
lower expected Brier score.

**Result.** Each panel has <<ms_legs>> legs. The first fit is at day <<ms_first_refit>>, and
<<ms_fits>> fits score <<ms_scored>> legs on <<ms_scored_dates>> dates; every row below uses those
legs. Brackets are 95% percentile intervals from <<ms_boot>> date-clustered bootstrap replicates.
The walk-forward fits are held fixed in the resampling, so the intervals leave out the noise of
estimating them.

| Quantity | Planted | Null |
|---|---|---|
| raw model $\Delta BS$ over market | <<ms_planted_delta_bs>> | <<ms_null_delta_bs>> |
| raw model skill score against market | <<ms_planted_bss_mkt>> | <<ms_null_bss_mkt>> |
| reliability slope, raw model | <<ms_planted_slope_raw>> | <<ms_null_slope_raw>> |
| reliability slope, market | <<ms_planted_slope_market>> | <<ms_null_slope_market>> |
| reliability slope, recalibrated blend | <<ms_planted_slope_recal>> | <<ms_null_slope_recal>> |
| blend Brier gain over market | <<ms_planted_gain_vs_market>> | <<ms_null_gain_vs_market>> |
| blend Brier gain over recalibrated market | <<ms_planted_gain_vs_market_recal>> | <<ms_null_gain_vs_market_recal>> |

In the planted panel the interval for the raw model's $\Delta BS$ <<ms_planted_delta_bs_zero>>, and
the interval for the blend's gain over the recalibrated market
<<ms_planted_gain_vs_market_recal_zero>>. In the null panel the interval for the raw model's
$\Delta BS$ <<ms_null_delta_bs_zero>>, and the interval for the blend's gain over the recalibrated
market <<ms_null_gain_vs_market_recal_zero>>.
The comparison with the recalibrated market separates what the model adds from what refitting the
market price alone would give.

In the null panel the market probability is the true one, so any departure of its slope from 1 is
sampling variation in the scored outcomes. The blend's coefficients are fitted to past outcomes only,
and its slope is then measured on the later legs those fits score. That slope carries the estimation
error of the fits as well as the noise in the scored outcomes, while its interval holds the fits
fixed, so the interval is not a calibration test of the method.

![Reliability on the planted panel and the blend's Brier gains on both panels](figures/market_skill.png)

### 6.3 Hit rate against price: the edge identity

**Method.** An entry buys one contract paying 1 on the event at ask $a$ with fee $f = <<ei_fee_rate>>\,a$.
With outcome $y$ and gain $g = y - a - f$, the mean gain per contract satisfies an identity:
$\bar g = \bar y - \bar a - \bar f$, hit rate minus mean ask minus mean fee. The break-even hit rate
is therefore $\bar a + \bar f$. With $w = 1/a$, the mean return per dollar of ask price (the fee is
paid on top) splits exactly as
$\overline{g/a} = \bar g\,\bar w + \mathrm{cov}(g, w)$, with the population covariance, and
$\bar g\,\bar w = \bar g/\bar a + \bar g\,(\bar w - 1/\bar a)$. The ratio $\bar g/\bar a$ is total
gain over total ask spent when each entry buys one contract; $\overline{g/a}$ is the same quantity
when each entry instead spends the same amount at the ask. By Jensen's inequality $\bar w \ge 1/\bar a$, so the Jensen
term takes the sign of the mean gap. Entries are the legs where model probability minus $a + f$
exceeds <<ei_min_edge>>.

**Planted truth.** The expected gap of the selected entries is the mean of $\pi - a - f$, with $\pi$
the panel's true probability. In the planted panel the model sees information with standard deviation
<<ei_info_sd>> (on the logit scale) that the market does not. In the null panel it sees none: the
market probability is the true one and the ask adds a 0.02 half-spread to it (rounded to a 0.01
tick, capped at 0.99), so every leg has a negative expected gap and entries come from the model's
noise alone. The largest expected gap over all null legs is <<ei_null_max_expected_gap_all_legs>>.

**Result**, with a 95% percentile interval for the gap from <<ei_boot>> date-clustered bootstrap
replicates. The decomposition terms are point values without intervals.

| Quantity | Planted | Null |
|---|---|---|
| entries (of <<ei_planted_legs>> legs) | <<ei_planted_entries>> | <<ei_null_entries>> |
| dates with an entry | <<ei_planted_dates>> | <<ei_null_dates>> |
| hit rate $\bar y$ | <<ei_planted_hit>> | <<ei_null_hit>> |
| mean ask $\bar a$ | <<ei_planted_ask>> | <<ei_null_ask>> |
| mean fee $\bar f$ | <<ei_planted_fee>> | <<ei_null_fee>> |
| gap $\bar g$ | <<ei_planted_gap>> | <<ei_null_gap>> |
| gap interval, low | <<ei_planted_gap_lo>> | <<ei_null_gap_lo>> |
| gap interval, high | <<ei_planted_gap_hi>> | <<ei_null_gap_hi>> |
| expected gap (planted truth) | <<ei_planted_expected_gap>> | <<ei_null_expected_gap>> |
| mean return per dollar of ask | <<ei_planted_mean_return>> | <<ei_null_mean_return>> |
| $\bar g/\bar a$ | <<ei_planted_gbar_over_qbar>> | <<ei_null_gbar_over_qbar>> |
| Jensen term | <<ei_planted_jensen_term>> | <<ei_null_jensen_term>> |
| price term $\bar g\,\bar w$ | <<ei_planted_price_term>> | <<ei_null_price_term>> |
| covariance term | <<ei_planted_cov_term>> | <<ei_null_cov_term>> |

In the planted panel the gap interval <<ei_planted_gap_zero>> and the expected gap
<<ei_planted_expected_position>> it. In the null panel the gap interval <<ei_null_gap_zero>> and the
expected gap <<ei_null_expected_position>> it. <<ei_null_gap_note>>

**Hit rate by price.** Entries are cut at the quintiles of their ask (tied asks share a bin, so bin
sizes differ). Break-even is the mean ask plus the mean fee of the bin.

<<ei_table>>

In the planted panel the Wilson interval lies wholly above break-even in <<ei_planted_bins_above>> of
<<ei_planted_bins>> bins, wholly below it in <<ei_planted_bins_below>> and includes it in
<<ei_planted_bins_include>>. In the null panel the counts are <<ei_null_bins_above>> above,
<<ei_null_bins_below>> below and <<ei_null_bins_include>> including, and the hit rate itself is above
break-even in <<ei_null_points_above>> of <<ei_null_bins>> bins; since every null entry has a negative
expected gap, such a point is sampling variation. The Wilson intervals treat entries as independent,
which holds here because legs are drawn independently, also within a date; they are not adjusted for
looking at several bins. A bin holds only part of the entries, so its interval is wider than one for
all of them would be, and an interval that includes break-even does not show that the bin has no edge.

**Sample size.** For a one-sided test of a hit rate against its break-even value $\pi_0$, the normal
approximation gives
$n = \left((z_{1-\alpha}\sqrt{\pi_0(1-\pi_0)} + z_{1-\beta}\sqrt{\pi_1(1-\pi_1)})/\delta\right)^2$
with $\pi_1 = \pi_0 + \delta$. At an all-in price of $\pi_0$ = <<ei_pi0>>, a lift of $\delta$ = <<ei_delta>>,
$\alpha = 0.05$ and 80% power it is about <<ei_sample_size>> independent entries. Positively correlated
entries would need more.

![Hit rate against mean ask by price quintile, planted and null panels](figures/edge_identity.png)

### 6.4 Controls that choose by price: market favourite and price-matched legs

**Method.** The rule buys a leg when model probability minus the all-in price $a + f$ exceeds
<<ct_min_edge>>, with $f = <<ct_fee_rate>>\,a$. Two controls are built on the dates where it has at
least one entry. The *market favourite* buys, once per date, the leg with the highest ask, whether or
not the rule bought it. The *price-matched* control buys, for each entry, the leg of the same date
that the rule did not buy and whose ask is nearest (ties go to the first leg; one leg can match
several entries; an entry has no match when the rule bought every leg of its date). Neither control
looks at outcomes. The model still decides which dates both trade and which legs are left to match.
The gap of a leg is $g = y - a - f$, so zero is break-even: a hit rate equal to ask plus fee. Each
leg set's gap is a mean over its legs. The paired difference is, date by date, the mean gap of the
rule's entries minus the mean gap of the control's legs, averaged over dates with equal weight; it
therefore need not equal the difference of the two gaps.

**Planted truth.** Each panel has <<ct_days>> dates of <<ct_cells>> legs. The market observes a logit
$m$, the outcome has probability $\pi = \sigma(m + u)$, and the ask is the market probability plus a
<<ct_half_spread>> half-spread, rounded to a <<ct_tick>> tick and kept inside the price range. In
`forecast_edge`, $u$ has standard deviation <<ct_info_sd>>, the model sees it and the market does
not, and the market probability is calibrated given $m$. In `price_edge`, $u = 0$ and the market
probability is $\sigma(<<ct_price_bias>>\,m)$, which underprices favourites and overprices long
shots: the model has no information beyond what the price carries (up to tick rounding), so any
expected profit comes from the price bias. The expected gap is the mean of $\pi - a - f$ over the
chosen legs, and the expected difference is the paired statistic with $\pi$ in place of $y$.

**Result**, with 95% percentile intervals from <<ct_boot>> date-clustered bootstrap replicates, not
adjusted for the number of comparisons. The expected value lies inside the interval in
<<ct_inside>> of the <<ct_checked>> rows of the two tables.

<<ct_set_table>>

<<ct_diff_table>>

In `forecast_edge` the interval for the rule's gap <<ct_forecast_edge_strategy_zero>>, and the
interval for the rule minus the price-matched control <<ct_forecast_edge_diff_matched_zero>>. The
favourite's expected gap is <<ct_forecast_edge_favourite_expected>>, and the interval for its realised
gap <<ct_forecast_edge_favourite_zero>>. <<ct_forecast_favourite_note>> A leg picked by price alone has
no expected advantage over a calibrated market and pays the half-spread and the fee; because the dates
kept depend on the model, the favourite's expected gap need not equal minus those costs exactly. The
price-matched legs are ones the rule passed over: where the model carries information, legs it rejects are worse
on average than all legs at the same price. For the matched legs here the mean of $\pi$ minus the
market probability, which is zero in expectation over all legs at a price, is <<ct_matched_shift>>, and
their expected gap is
<<ct_forecast_edge_matched_expected>>, so the paired difference compares picked legs with
passed-over legs, not with randomly chosen ones.

In `price_edge` the interval for the favourite control's gap <<ct_price_edge_favourite_zero>>. <<ct_price_structure_note>> The interval for the rule's gap
<<ct_price_edge_strategy_zero>>, and the interval for the rule minus the favourite
<<ct_price_edge_diff_favourite_zero>>. <<ct_price_favourite_note>> The interval for the rule minus
the price-matched control <<ct_price_edge_diff_matched_zero>>, and the expected difference is
<<ct_price_edge_diff_matched_expected>>. <<ct_price_matched_note>> The rule buys the dearer legs
here: matched entries have mean ask <<ct_price_edge_entry_ask>> and their matches
<<ct_price_edge_match_ask>> (mean absolute distance <<ct_price_edge_distance>>, with <<ct_cells>> legs
per date to choose from). The model's logit is steeper than the market's biased one, so it favours
favourites, and the nearest leg it passed over is usually cheaper. At an equal
ask an entry and a passed-over leg have the same expected gap in this panel (up to tick rounding and the price limits), so
an expected difference comes from the unequal prices and not from information.

**Coverage.** The favourite is also one of the rule's entries on <<ct_forecast_edge_favourite_entries>>
of <<ct_forecast_edge_favourite_n>> dates in `forecast_edge` and on
<<ct_price_edge_favourite_entries>> of <<ct_price_edge_favourite_n>> in `price_edge`. Entries without
a price match number <<ct_forecast_edge_unmatched>> and <<ct_price_edge_unmatched>>; the matched
control uses <<ct_forecast_edge_matched_legs>> and <<ct_price_edge_matched_legs>> distinct legs.

![Gap per contract of the rule and the two controls in both panels](figures/control.png)

### 6.5 How much to stake: a size curve on the depth ladder

**Method.** Every entry gets the same stake $s$ in dollars and walks its own ask ladder of
<<sz_levels>> levels: level $k = 0, 1, \dots$ is priced at the ask plus $k$ times
<<sz_level_step>> (capped at one minus the <<sz_tick>> tick), holds <<sz_level_size>> contracts and
costs its price times $1 + <<sz_fee_rate>>$ per contract. A stake larger than the whole book buys
the book and no more. With $c_i(s)$ the contracts bought and $x_i(s)$ the cash spent by entry $i$,
the realised total is $P(s) = \sum_i [c_i(s)\,y_i - x_i(s)]$, on a grid from 0 to <<sz_max>> dollars
in steps of <<sz_step>>. Two stakes are read from it: $s^*$, the smallest stake that maximises $P$
(an in-sample maximiser), and $s_0$, the first stake above $s^*$ with $P \le 0$. Whole dates are then
resampled <<sz_boot>> times, each replicate giving a whole curve. The lower curve is the
<<sz_q>> quantile of the replicates at each stake (pointwise, not a simultaneous band), $s_{lb}$ is
its smallest maximiser (also chosen on this sample), and the interval for $s^*$ is the <<sz_ci_level>>%
percentile interval of the replicates' maximisers.

**Planted truth.** The panel has <<sz_days>> dates of <<sz_cells>> legs; the model sees information
with logit standard deviation <<sz_info_sd>> that the market lacks. The rule enters a leg when model
probability minus the all-in first-level ask exceeds <<sz_min_edge>>; deeper levels are no cheaper
than the price it tested. With $\pi_i$ the true probability, the expected total for these entries
and books is $\sum_i [\pi_i\,c_i(s) - x_i(s)]$, and its maximiser and return to zero are the planted
values.

**Result** on <<sz_entries>> entries over <<sz_dates>> dates:

<<sz_table>>

The in-sample maximiser $s^*$ is <<sz_s_star>> dollars, with interval <<sz_s_star_lo>> to
<<sz_s_star_hi>> dollars; the planted maximiser, <<sz_s_star_true>> dollars, <<sz_true_position>>
that interval. $s_{lb}$ is <<sz_s_lb>> dollars, <<sz_lb_position>> $s^*$.<<sz_lb_note>>
<<sz_s0_sentence>> <<sz_s0_true_sentence>> The realised total at $s^*$ is the maximum over the grid
on the same outcomes that chose $s^*$: averaged over outcome draws it is no smaller than the expected
total at the chosen stake, so as an estimate of that total it is biased upward, although a single
sample can fall below it.

![Realised, lower and expected total PnL against the stake per entry](figures/sizing.png)

### 6.6 Stale quotes: cap the book age before the rule selects

**Method.** The rule enters a leg when model probability minus the all-in price $a(1 + <<st_fee_rate>>)$
exceeds <<st_min_edge>>. The *capped* run first removes every leg whose book is more than <<st_cap>>
minutes old at the decision and applies the rule to the rest; the *uncapped* run applies it to all
legs. This rule judges each leg on its own, so filtering before or after selection would give the same
entries here; for a rule that ranks legs against each other, an old quote can displace a fresh one
unless it is removed first. The gap of a set of entries is the mean of $y - a(1 + <<st_fee_rate>>)$.
The uncapped entries are scored twice, at the quoted ask $a$ and at the ask $a'$ that a fresh book
shows (as if each were filled there, whether or not the rule would still take it). The difference of
the two is the *phantom* part, the mean of $(a' - a)(1 + <<st_fee_rate>>)$ over the entries, which
uses no outcomes.

**Planted truth.** The panel has <<st_days>> dates of <<st_cells>> legs, and the model sees
information with logit standard deviation <<st_info_sd>> that the market lacks. Each book is stale
with probability <<st_fraction>>: it was quoted when the market's logit differed from its current value
by a normal draw with standard deviation <<st_drift_sd>>. Here <<st_stale_legs>> of <<st_legs>> legs
are stale. The reference is the same panel (same probabilities, model views and outcomes) with no
stale books. Book age separates the two kinds exactly in this panel: the oldest book the cap keeps is
<<st_oldest_kept>> minutes old and the youngest it drops <<st_youngest_dropped>>. With real books age
is only a sign of staleness, and this demo says nothing about where to put the cap.

**Result**, with <<st_ci_level>>% percentile intervals from <<st_boot>> date-clustered bootstrap
replicates, not adjusted for the number of comparisons. The expected gap is the mean of the true
probability $\pi$ minus the price and fee over the same entries.

<<st_set_table>>

The expected gap in the first row is computed at the quoted ask too, so it contains the same phantom
as the realised figure and is not an edge that could be collected; compare it with the third row,
which has the same entries at fresh prices.

At quoted prices the uncapped gap is <<st_gap_uncapped>>, of which <<st_phantom>> is phantom: at fresh
prices the same entries show <<st_gap_executable>>. The interval for that executable gap
<<st_executable_zero>>.<<st_executable_note>> The capped gap is <<st_gap_capped>> with phantom
<<st_phantom_capped>>, and its interval <<st_capped_zero>>. <<st_lower_note>> The expected capped gap,
<<st_gap_oracle>>, <<st_oracle_position>> the capped interval; realised minus expected is the mean of
$y - \pi$ over those entries.<<st_oracle_note>>

**Where the phantom comes from.** The rule entered <<st_rate_stale>>% of the stale legs and
<<st_rate_fresh>>% of the fresh ones, so stale books are <<st_share_legs>>% of all legs and
<<st_share_entries>>% of the uncapped entries (<<st_n_stale_selected>> of <<st_uncapped_n>>). Over all
stale legs, the fresh price plus fee exceeds the quoted one by <<st_move_all>> per contract on average
(<<st_ci_level>>% interval <<st_move_all_lo>> to <<st_move_all_hi>>, which <<st_move_all_zero>>);
over the stale legs the rule entered, by <<st_move_selected>>. The current and the old market logit are
both distributed symmetrically about zero, so in this generator the all-leg average has expectation
zero up to tick rounding and the price limits.<<st_move_all_note>> <<st_selection_note>>

<<st_group_table>>

<<st_hit_note>> For the stale entries the mean of $y - \pi$ is <<st_residual>>, with interval <<st_residual_lo>> to
<<st_residual_hi>>, which <<st_residual_zero>>.<<st_residual_note>> The rule does not see outcomes,
so this mean has expectation zero: an old quote changes what a fill appears to cost, not the leg's
chance of winning.

**What the cap gives up.** The capped entries are exactly the reference's entries on legs whose book
is fresh here: <<st_capped_n>> of its <<st_ref_n>>, so <<st_forgone>> are lost with the old books.
The stale entries of the uncapped run have an expected gap of <<st_stale_expected_fresh>> per contract
at the fresh price. <<st_cost_note>>

![Gap per contract with and without the cap, and the book ages](figures/stale.png)

The diamonds are expected gaps under the planted probabilities; the grey bar is the expected capped
gap, which uses no outcomes and is drawn without an interval.

## 7. LMSR and the logarithmic score

`docs/theory/lmsr_log_score.md` shows that the LMSR cost function of Hanson (2003) is a sequential
logarithmic scoring rule, and a simulation reproduces the cost identity to numerical precision.

## 8. Reproducing

`make demo` runs offline from the committed sample: the forecast skill study, the backtest studies,
the companion demos of section 6, the figures, the interactive-page grids, this report, the results
section of the README and a check of a curated metric subset (`reports/golden_metrics.json`) against
its tolerances. It completes in about a minute on a laptop; the bootstrap, power-curve and companion
demo steps are timed separately by `make bench`. All seeds are fixed, so reruns reproduce the
committed outputs.

## 9. Limitations

- **Archive fidelity.** The Previous-Runs archive is reconstructed by Open-Meteo. Its day-ahead
  values were not compared with forecasts fetched live, so their fidelity to what a live fetch
  would have shown is unverified.
- **Publication times.** The archive records no publication time. `known_at` is derived from the
  nominal 6-hourly cycle plus a stated 6 hour lag, and observations are assumed known at 12:00 UTC
  on the following day. Neither is measured.
- **London truth.** The London market's principal airport station (London City Airport) is not in
  GHCN-D. The
  series used is the Heathrow record from ECA&D, about 25 km away, and its dates are shifted
  forward by one day (the value labelled day $d$ matches the observed maximum of day $d + 1$;
  evidence in `docs/sources.md`, mechanism unverified). London results describe Heathrow.
- **Truth versus settlement.** Contracts settle on an official station observation as defined in
  each market's rules. The truth here is the GHCN-D daily maximum, a related but different
  quantity.
- **Baselines.** Climatology uses the trailing one-year window, so each day-of-year estimate rests
  on about 31 serially correlated observations and its standard deviation is noisy; a calibrated
  Gaussian climatology would score 0.564, against <<crps_clim>> here. The raw NWP baseline is
  uncorrected (no bias or spread calibration), so part of the EMOS gain over it plausibly reflects
  correcting a systematic bias and a mis-scaled spread of a single deterministic GFS value; this
  study does not decompose the gain, and a bias-corrected baseline would narrow it.
- **Scope of the skill study.** One public NWP source, one fixed day-ahead lead, three cities
  pooled, 2024-10 onward. GFS hourly values are null from 2023-12-30 to 2024-01-18; days with a
  missing hour are dropped (21 to 22 per city).
- **Skill interval.** The Newey-West interval relies on the asymptotic approximation with a
  rule-of-thumb bandwidth; the daily score differences are autocorrelated, which an
  independent-date bootstrap ignores.
- **Simulated books.** The generator parameters (sigma, overround, spread, fee, depth) and the
  nowcast weight $w$ are round numbers, not estimates from a venue. The leak is one specific
  mechanism: a same-day revision picked up by a date-only join. The bucket-book replay sees only
  level-1 quotes and its fills do not move the book.
- **Companion leg panel.** Its parameters are illustrative round numbers. Legs are drawn
  independently, also within a date, so the date-clustered intervals are not stressed by
  within-date dependence. Ladders are static, with equal size at every level, and are not refilled
  or moved by the demo's own orders. Book age separates stale from fresh books exactly.
- **Edge detection.** The detection statistic uses realised outcomes. The $\delta$ = 0.15 power
  estimate is limited by the grid and by Monte Carlo noise (about <<power_se_0>> days at one
  standard error).

### Next steps: running this code against live fills

This repository has not been run against live fills; the live record in the paper is analysed
separately. To run it against them:

- Record order-book snapshots and order and fill logs with exchange timestamps, then replay
  against those instead of simulated books.
- Fill against depth (volume-weighted across levels) and estimate fill probability, queue position
  and adverse selection from the fill log, rather than assuming full level-1 execution.
- Measure the publication lag by fetching forecasts live for several weeks and comparing them with
  the archive values, then replace the assumed `known_at` with the observed one.
- Score against the contract's own settlement value and use a London station that matches the
  market's airport station.
- Fix the evaluation protocol and the number of strategy variants before examining fills, and
  report all of them.

## Appendix: library notes and layout

`weather_pm_quant.evaluation` is a numpy-in/numpy-out library; scores are losses (lower is better)
returned per observation so they can be pooled, differenced or resampled.

- **Scores:** `brier_score`, `log_score`, `log_score_categorical` and `crps_gaussian` (closed form,
  checked against numerical integration). `standardised_crps_gaussian` divides by the
  climatological standard deviation, which makes it unit-free.
- **Calibration:** `reliability_curve`, `murphy_decomposition`, `pit_gaussian`, `pit_histogram`.
- **Inference:** `diebold_mariano` (Newey-West, Harvey-Leybourne-Newbold, Student-$t$),
  `newey_west_variance`, `hln_factor`, and `date_cluster_bootstrap`, which resamples whole dates.
- **LMSR:** `lmsr_cost`, `lmsr_prices`, `simulate_lmsr`; the derivation is in
  `docs/theory/lmsr_log_score.md`.

The tests use closed forms, hand-computed cases and simulations: CRPS against quadrature, the
Diebold-Mariano statistic and HLN factors by hand, the Murphy identity recomputed independently,
Kelly sizing against a numerical maximiser, settlement PnL by hand, the leaky and guarded
visibility rules, the recovered edge within three standard errors, the null rejection rate against
its exact interval, and the power curve against the closed form.

```
src/weather_pm_quant/
  schemas.py     frozen dataclasses at module boundaries: Forecast, Observation, MarketSnapshot, Fill
  store/         append-only Parquet tables, DuckDB views, as-of reads and ASOF JOIN
  ingest/        NOAA GHCN-D, Open-Meteo Previous-Runs, Polymarket parsers, sample builder
  synthetic/     generators with planted truth: temperature-bucket books and a binary-leg panel
  forecast/      climatology, raw NWP and Gaussian EMOS; rolling out-of-sample skill study
  evaluation/    scoring rules, calibration, market skill, multiplicity, Diebold-Mariano, bootstrap, LMSR
  markets/       bucket grid, de-vig methods, implied distribution
  backtest/      causal replay, fills, Kelly, edge tests, identity, controls, size curve, stale cap
  companion/     one planted-truth demo per paper method, written to companion.json
  reporting/     golden metrics check, report and README rendering, page grids, benchmark, demo run
tests/           pytest suite (analytic and known-value cases)
data/sample/     committed sample (NOAA TMAX, Open-Meteo day-ahead), seeded Polymarket-shaped fixtures
reports/         REPORT.md, forecast_skill.json, backtest.json, companion.json, golden_metrics.json,
                 figures/
site/            static interactive page (Plotly.js) and its JSON grids
docs/            sources.md, POLYMARKET.md, theory/
```

## References

Gneiting, Raftery, Westveld and Goldman (2005), *Calibrated probabilistic forecasting using
ensemble model output statistics and minimum CRPS estimation*. Gneiting and Raftery (2007), *Strictly
proper scoring rules, prediction, and estimation*. Diebold and Mariano (1995). Harvey, Leybourne and
Newbold (1997). Newey and West (1987). Hanson (2003), *Combinatorial information market design*.
Kelly (1956). Thorp (2006).

Forecast data: Open-Meteo.com (CC BY 4.0, https://open-meteo.com/); daily maxima derived from
hourly values. Observations: NOAA GHCN-Daily (public domain); London series from ECA&D (see
`docs/sources.md`).
