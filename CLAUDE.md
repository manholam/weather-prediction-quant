# Working in this repo

Research code for daily-maximum-temperature forecasts and the prediction markets that settle on them.
The data are public: weather observations, GFS forecasts and Polymarket order books.

**Principle:** every claim is tested on real public data, using only what was known at the time, and
reported whichever way it falls.

## Commands

```
uv sync            # install; uv provides Python 3.12
make test          # ruff, mypy --strict on src, pytest with coverage
make skill         # forecast skill study -> reports/airport_skill.json
make demo          # offline end-to-end run: studies, market result check, figures, REPORT, README
make agent-check   # agent files refer to real things; a planted look-ahead bug is caught
make sample        # rebuild the forecast files and GFS file times from public sources (network)
```

For one test file: `uv run pytest tests/test_store.py`.

## Module map

Folders under `src/weather_pm_quant/`. Read a module's docstring before changing it.

| Folder | Holds |
|---|---|
| store | append-only Parquet tables with as-of reads |
| ingest | download, parsing and checks of public data; sets `known_at_utc` |
| forecast | forecast models and the rolling skill study |
| evaluation | proper scores, tests and intervals that allow for dependence, multiple testing |
| markets | settlement buckets, removing the margin from quotes |
| backtest | fees, filling down an order book, Kelly sizing |
| studies | the four studies on the committed data; the market study is run once and never rerun |
| reporting | report, README results, figures, golden check, market result check, page |

Data sources, and how each `known_at_utc` is set, are in `docs/sources.md`.

## Invariants

1. Every stored row carries `known_at_utc`: when a decision maker could first have seen it. If the
   time is assumed and not measured, the docs say so.
2. Decisions read through the as-of store (`Store.as_of`, `Store.asof_join`) at the decision time.
   Only scoring may read the truth afterwards, and that read never feeds a fit or a forecast.
3. Every new input gets a leak test: inject a row published after the decision time and show that
   nothing changes. Copy the pattern in `tests/test_forecast.py::TestAsOfReads`.
4. No made-up data in analyses. Small hand-made inputs belong in unit tests only.
5. A new hypothesis test needs an analysis plan committed before its first run.
6. Dates, not rows, are the unit of evidence. Cities and price buckets on one date move together, so
   resample whole dates and report the number of dates.
7. Report results whichever way they fall, including nulls and tests that were dropped.
8. Result numbers in `README.md` and `reports/REPORT.md` are generated. Never type or edit them.

## Roles

- **Author agent:** writes the code, tests and plan. Runs `lookahead-audit` when an input, join or
  cut-off changes, and `prereg-check` before the first run of a new test.
- **Reviewer agent** (`result-reviewer`): read-only and started fresh. Give it file paths and the
  question, never the conclusion you hope for.
- **Human:** decides which questions to ask, which data to use and what gets published. Agents stop
  and ask on these; they do not push or publish.

How the roles fit together: `docs/AGENT_WORKFLOW.md`.

## Done means

- `make test` and `make agent-check` pass, and you ran them after the last change.
- Changed behaviour has a test that fails without the change.
- If results changed: they were regenerated, and the commit message says what moved and why.
- Every reviewer finding is fixed or answered in writing.
- What you could not check is stated.
