---
name: lookahead-audit
description: Use when a study gains or changes an input, a join, a training window or a date filter, or when a result looks too good. Checks that nothing was used before it was known.
---

# Look-ahead audit

Look-ahead means a decision used something nobody could have known at the time. Work from the code,
not from its docstrings. Write one table row per input:

| input | read at (file:line) | decision time | known at | assumed or measured | test that would fail |
|---|---|---|---|---|---|

## Steps

1. **Fix the decision time.** Find the line that sets it. It must come from what triggers the
   decision, such as the first publication of a forecast, and not from the target date alone.
2. **List every input.** Start at the result and walk back to the files. Include the quiet ones:
   scaling constants, climatology, bucket edges, fees, lists of cities, tuned parameters.
3. **Find when each input was known.** Follow `known_at_utc` to the ingest code that sets it. An
   event time, a model cycle time or a file date is not a publication time.
4. **Separate assumed from measured delay.** `docs/sources.md` lists the assumptions. For an assumed
   delay, ask how much later the data could really have arrived, and whether the result survives that.
5. **Check every join.** Joining on the target date alone picks up later versions. Use
   `Store.asof_join` with the decision time. Check the boundary (`<=` or `<`), time zones and
   daylight-saving days.
6. **Check training cut-offs.** The last training outcome must have been *published* by the decision
   time, not only have happened. Check that scaling and tuning use the same window as the fit.
7. **Check revisions.** If a source corrects old values, the study must use the version visible then.
   A source that serves only today's version hides this: write it down as a limit.
8. **Check selection.** Were dates, cities, thresholds or exclusions chosen after seeing outcomes?
   Were days dropped for a reason known only later? An as-of read cannot catch this. Look in the
   analysis plan and in `git log`.
9. **Keep scoring apart.** The truth used to score may be read afterwards. Check that no fit,
   forecast or filter touches it.

## Finish with a test

For every input, name the test that would fail if the leak existed. Existing ones:

- `tests/test_store.py::TestNoLookAhead`: the store never returns a future row.
- `tests/test_forecast.py::TestAsOfReads`: a forecast or observation published after the decision time
  does not change the skill study.

A store test does not cover a study that skips the store. If no test covers the input, write one:

1. Run the study on small hand-made data.
2. Add a row with an extreme value, known one second after the decision time. Results must not change.
3. Add the same row, known at the decision time. Results must change, or the test cannot see the input.

Then break the as-of read and watch the new test fail. `scripts/planted_lookahead.py` does this for the
skill study.

The audit is complete when every row of the table names a test. For a leak no test can catch, such as
selection, write what you read to rule it out, or that you could not.
