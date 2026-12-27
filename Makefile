.PHONY: demo test badges fetch sample bench site skill agent-check

# Local gate: lint, strict typing, tests with coverage.
test:
	uv run ruff check .
	uv run mypy --strict src
	uv run pytest --cov

# Static test-count and coverage badges in README.md, from a full test run (fails if the run fails).
badges:
	mkdir -p build
	uv run pytest --cov --cov-report=json -q > build/pytest_output.txt || (cat build/pytest_output.txt; exit 1)
	uv run python -m weather_pm_quant.reporting.readme badges-from-run build/pytest_output.txt coverage.json

# Offline end-to-end run (under a minute): skill and resampling studies, descriptive tables, a check
# that the committed market result matches its data and code, figures, report, README results, and a
# tolerance check of curated metrics against reports/golden_metrics.json.
demo:
	uv run python -m weather_pm_quant.reporting.demo

# Time of each study step of the demo against its budget; writes no committed file.
bench:
	uv run python -m weather_pm_quant.reporting.bench

# Static Pages artifact (page + figures) in build/site.
site:
	uv run python -m weather_pm_quant.reporting.site

# Live Polymarket snapshot (public Gamma/CLOB APIs) into the gitignored data/raw/ (optional).
fetch:
	uv run python -m weather_pm_quant.ingest.fetch

# Rebuild the airport forecast files and GFS file times from their public sources, and their entries
# in data/sample/MANIFEST.json. WARNING: this overwrites inputs of the market study, so `make demo`
# then fails its check; `git checkout data/sample` restores them.
sample:
	uv run python -m weather_pm_quant.ingest.airports

# Out-of-sample forecast skill at the three airports -> reports/airport_skill.json.
skill:
	uv run python -m weather_pm_quant.studies.airport_skill

# Agent files refer to things that exist, and a planted look-ahead bug is caught by the tests.
agent-check:
	uv run python scripts/check_agent_layer.py
	uv run python scripts/planted_lookahead.py
