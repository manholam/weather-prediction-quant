---
name: prereg-check
description: Use before the first run of a new hypothesis test on real data. Passes or blocks the run, depending on whether a complete analysis plan is already committed.
---

# Pre-registration check

Plans live in `docs/ANALYSIS_PLAN.md`, one section per test. If the file or the section is missing, the
answer is BLOCK: write the plan first. Do not run the test to help write it.

## Checklist

Each item needs a specific answer in the plan. "To be decided" is a block.

| Item | The plan must state |
|---|---|
| Hypothesis | the claim and its null, in a form that can turn out false |
| Estimand | the quantity, its population, period and units |
| Resampling unit | normally the date; how dependence between nearby dates is handled |
| Primary metric | one metric, with its formula or the function that computes it |
| Primary test | exactly one, with sidedness, level and settings such as lags; the rest is exploratory |
| Exclusions | which rows are dropped, by rules that do not look at outcomes |
| Missing data | what happens to a missing forecast, observation or quote, and how many there are |
| Family | how many tests, variants and subgroups count together, and the correction used |
| Detectable effect | the smallest effect the number of dates can detect at the stated power, and whether an effect that size is plausible |
| Already seen | every look at these data so far, by anyone, including plots and failed runs |
| Outcomes | what will be concluded and done if the result is positive, null, or negative |

If the detectable effect is larger than any plausible effect, a null result will say little. The plan
must say so before the run.

## Verify in git

The plan must be committed before the run. `<result>` is the file that the run will write.

```
git status --porcelain -- docs/ANALYSIS_PLAN.md       # must print nothing
git log -1 --format='%H %cI' -- docs/ANALYSIS_PLAN.md  # must print the plan commit
git log --oneline -- <result>                         # must print nothing before a first run
```

After the result is committed, check the order and look for later edits to the plan:

```
git merge-base --is-ancestor <plan-commit> <result-commit> && echo "plan came first"
git log --oneline <plan-commit>..HEAD -- docs/ANALYSIS_PLAN.md
```

Git shows the order of commits. It cannot show that nobody ran the test before committing, and commit
dates can be set by hand. Pushing the plan before the run adds a time the author does not control.

## Verdict

Reply `PASS` with the plan commit, or `BLOCK` with the items that are missing. There is no partial pass.
A change to the plan after the run is allowed only as a dated addition that says what changed and why;
the changed analysis is then exploratory.
