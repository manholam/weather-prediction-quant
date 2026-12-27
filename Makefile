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

# Offline end-to-end run (about a minute): skill study, backtest studies, companion demos, figures, page
# grids, report, README results, and a tolerance check of curated metrics against
# reports/golden_metrics.json.
demo:
	uv run python -m weather_pm_quant.reporting.demo

# Timing of the bootstrap and power-curve steps against their time budgets.
bench:
	uv run python -m weather_pm_quant.reporting.bench

# Static Pages artifact (page + JSON grids) in build/site.
site:
	uv run python -m weather_pm_quant.reporting.site build

# Live Polymarket snapshot (public Gamma/CLOB APIs) into the gitignored data/raw/ (optional).
fetch:
	uv run python -m weather_pm_quant.ingest.fetch

# Rebuild the committed real-data sample and data/sample/MANIFEST.json from NOAA and Open-Meteo.
sample:
	uv run python -m weather_pm_quant.ingest.sample

# Rolling out-of-sample forecast skill of the three models -> reports/forecast_skill.json.
skill:
	uv run python -m weather_pm_quant.forecast.skill

# Agent files refer to things that exist, and a planted look-ahead bug is caught by the tests.
agent-check:
	uv run python scripts/check_agent_layer.py
	uv run python scripts/planted_lookahead.py
