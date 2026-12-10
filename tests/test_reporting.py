"""Golden metrics, report rendering, interactive-page grids, Pages build and timing budget."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from weather_pm_quant.companion.registry import CompanionSettings, Demo
from weather_pm_quant.reporting import bench, golden
from weather_pm_quant.reporting.bench import DEMO_BUDGET_S, STEP_BUDGET_S, run_benchmark
from weather_pm_quant.reporting.readme import (
    main as readme_main,
)
from weather_pm_quant.reporting.readme import (
    parse_pytest_passed,
    render_badges,
    render_results,
    replace_block,
)
from weather_pm_quant.reporting.render import _p_text, render, values
from weather_pm_quant.reporting.site import build_pages, pnl_grid, power_grid, write_grids

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
Results = tuple[dict[str, Any], dict[str, Any], dict[str, Any]]


@pytest.fixture(scope="module")
def results() -> Results:
    return golden.load_reports(REPORTS)


class TestGolden:
    def test_committed_results_match_the_golden_file(self) -> None:
        assert golden.check(REPORTS) == []

    def test_deviation_beyond_tolerance_is_reported(self, results: Results) -> None:
        gold = json.loads((REPORTS / "golden_metrics.json").read_text())
        actual = golden.extract_metrics(*results)
        actual["skill.crps.emos"] += 0.01  # tolerance is 1e-3
        problems = golden.compare(actual, gold)
        assert len(problems) == 1 and problems[0].startswith("skill.crps.emos")

    def test_deviation_within_tolerance_passes(self, results: Results) -> None:
        gold = json.loads((REPORTS / "golden_metrics.json").read_text())
        actual = golden.extract_metrics(*results)
        actual["skill.crps.emos"] += 5e-4
        actual["backtest.null.leaky.cross.mean_daily_pnl"] *= 1.01
        assert golden.compare(actual, gold) == []

    def test_missing_metric_is_reported(self, results: Results) -> None:
        gold = json.loads((REPORTS / "golden_metrics.json").read_text())
        actual = golden.extract_metrics(*results)
        del actual["skill.dm.statistic"]
        assert any("missing" in p for p in golden.compare(actual, gold))

    def test_golden_is_a_small_curated_subset(self) -> None:
        gold = json.loads((REPORTS / "golden_metrics.json").read_text())
        assert 20 <= len(gold["metrics"]) <= 90
        assert (REPORTS / "golden_metrics.json").stat().st_size < 20_000


class TestReport:
    def test_committed_report_is_the_rendering_of_the_committed_results(
        self,
        results: Results,
    ) -> None:
        assert (REPORTS / "REPORT.md").read_text() == render(*results)

    def test_unfilled_placeholder_is_an_error(self, results: Results) -> None:
        with pytest.raises(KeyError):
            render(*results, template="x <<no_such_value>>")

    def test_numbers_come_from_the_results(self, results: Results) -> None:
        v = values(*results)
        assert v["crps_emos"] == f"{results[0]['pooled_standardised_crps']['emos']:.3f}"
        assert v["fpr_pct"] == f"{100 * results[1]['null_fpr']['rate']:.1f}"

    def test_p_text_floor(self) -> None:
        assert _p_text(2e-14) == "p < 0.001"
        assert _p_text(0.0123) == "p = 0.012"

    def test_pre_specified_is_qualified(self, results: Results) -> None:
        text = " ".join(render(*results).split())
        hits = [m.start() for m in re.finditer("pre-specified", text)]
        assert hits
        for i in hits:
            assert "no external registry" in text[max(0, i - 200) : i + 200], text[i : i + 80]

    def test_figures_referenced_by_the_report_exist(self) -> None:
        text = (REPORTS / "REPORT.md").read_text()
        for rel in re.findall(r"\]\((figures/[^)]+)\)", text):
            assert (REPORTS / rel).is_file(), rel


class TestSite:
    def test_committed_grids_match_the_backtest_results(
        self,
        results: Results,
    ) -> None:
        data = ROOT / "site" / "data"
        assert json.loads((data / "power_curve.json").read_text()) == json.loads(
            json.dumps(power_grid(results[1]))
        )
        assert json.loads((data / "leak_vs_guard.json").read_text()) == json.loads(
            json.dumps(pnl_grid(results[1]))
        )

    def test_write_grids_is_deterministic(self, tmp_path: Path) -> None:
        a = write_grids(REPORTS / "backtest.json", tmp_path / "a")
        b = write_grids(REPORTS / "backtest.json", tmp_path / "b")
        assert [p.read_bytes() for p in a] == [p.read_bytes() for p in b]

    def test_pages_artifact_has_the_page_and_every_file_it_fetches(self, tmp_path: Path) -> None:
        out = build_pages(tmp_path / "site")
        html = (out / "index.html").read_text()
        fetched = re.findall(r'getJSON\("([^"]+)"\)', html)
        assert fetched and all((out / rel).is_file() for rel in fetched)
        cdn = re.findall(r'<script src="(https://[^"]+)"', html)
        assert len(cdn) == 1
        assert re.search(r"plotly\.js-dist-min@\d+\.\d+\.\d+/", cdn[0])  # exact pinned version

    def test_pnl_grid_series_have_one_value_per_day(self, results: Results) -> None:
        grid = pnl_grid(results[1])
        n = results[1]["settings"]["replay_days"]
        for edge in grid.values():
            assert len(edge["series"]) == 4
            assert all(len(s["cumulative_pnl"]) == n for s in edge["series"].values())


class TestBenchmark:
    def test_scaled_steps_run_within_their_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # No companion demos here: they carry no wall-clock assertions in the tests.
        monkeypatch.setattr(bench, "DEMOS", [])
        # A tenth of the demo Monte Carlo sizes against a third of the budgets (slow runners).
        timings = run_benchmark(scale=0.1)
        assert [t.name.split(" (")[0] for t in timings] == [
            "skill bootstrap",
            "backtest cell bootstrap",
            "false-positive study",
            "power curve",
        ]
        assert all(t.seconds < STEP_BUDGET_S / 3 for t in timings)
        assert sum(t.seconds for t in timings) < DEMO_BUDGET_S / 3

    def test_each_companion_demo_is_a_timed_step(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[CompanionSettings] = []

        def run(settings: CompanionSettings) -> dict[str, Any]:
            seen.append(settings)
            return {}

        demo = Demo("fake", run, lambda res, path: None, "fake.png")
        monkeypatch.setattr(bench, "DEMOS", [demo])
        timings = run_benchmark(scale=0.01)
        assert timings[-1].name == "companion demo: fake"
        assert seen == [CompanionSettings().scaled(0.01)]


class TestFigures:
    def test_forecast_skill_figure_is_written(self, results: Results, tmp_path: Path) -> None:
        from weather_pm_quant.reporting.figures import plot_forecast_skill

        path = tmp_path / "f" / "skill.png"
        plot_forecast_skill(results[0], path)
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


class TestBadges:
    def test_render_badges(self) -> None:
        block = render_badges(312, 91.4)
        assert "https://img.shields.io/badge/tests-312%20passed-brightgreen" in block
        assert "https://img.shields.io/badge/coverage-91%25-brightgreen" in block

    def test_coverage_is_rounded_down(self) -> None:
        assert "coverage-91%25" in render_badges(1, 91.99)

    def test_replace_block_replaces_only_block(self) -> None:
        text = "a\n<!-- x:start -->\nold\n<!-- x:end -->\nb\n<!-- y:start -->\nz\n<!-- y:end -->\n"
        assert replace_block(text, "x", "new") == text.replace("old", "new")

    @pytest.mark.parametrize("text", ["none", "<!-- x:start -->", "<!-- x:end --><!-- x:start -->"])
    def test_replace_block_needs_both_markers(self, text: str) -> None:
        with pytest.raises(ValueError, match="markers"):
            replace_block(text, "x", "new")

    def test_parse_pytest_passed(self) -> None:
        assert parse_pytest_passed("312 passed, 2 skipped in 98.1s") == 312
        output = "tests/a.py ..\nTotal coverage: 93.00%\n== 5 passed in 61.00s (0:01:01) ==\n"
        assert parse_pytest_passed(output) == 5

    def test_parse_pytest_passed_needs_a_summary(self) -> None:
        with pytest.raises(ValueError, match="summary"):
            parse_pytest_passed("2 failed in 1.0s")

    def test_badges_command_reads_the_run_outputs(self, tmp_path: Path) -> None:
        readme = tmp_path / "README.md"
        readme.write_text("<!-- badges:start -->\n<!-- badges:end -->\n")
        summary = tmp_path / "pytest.txt"
        summary.write_text("....\n7 passed in 1.00s\n")
        coverage = tmp_path / "coverage.json"
        coverage.write_text(json.dumps({"totals": {"percent_covered": 93.7}}))
        readme_main(["badges-from-run", str(summary), str(coverage)], readme)
        assert readme.read_text().count("tests-7%20passed") == 1
        assert "coverage-93%25" in readme.read_text()
        readme_main(["badges", "8", "94.2"], readme)
        assert "tests-8%20passed" in readme.read_text()


SYNTHETIC = "All market results are synthetic by design; real data is used for forecast skill."
COMPANION = "Companion code to the working paper *Edge or Noise at Small n*."


class TestReadme:
    text = (ROOT / "README.md").read_text()

    def map_rows(self) -> list[list[str]]:
        section = self.text.split("## Paper section")[1].split("\n## ")[0]
        rows = [line for line in section.splitlines() if line.startswith("| §")]
        return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows]

    def test_readme_results_block_equals_rendering(self, results: Results) -> None:
        assert replace_block(self.text, "results", render_results(*results)) == self.text

    def test_results_numbers_follow_the_results(self, results: Results) -> None:
        comp = json.loads(json.dumps(results[2]))
        comp["sizing"]["s_star"] = 12345.0
        assert "12345" in render_results(results[0], results[1], comp)

    def test_results_command_rewrites_the_block(self, tmp_path: Path) -> None:
        readme = tmp_path / "README.md"
        readme.write_text("<!-- results:start -->\nstale\n<!-- results:end -->\n")
        readme_main(["results"], readme)
        assert "stale\n" not in readme.read_text()
        assert "**Forecast skill (real data).**" in readme.read_text()

    def test_synthetic_sentence_is_directly_under_the_thesis(self) -> None:
        lines = self.text.splitlines()
        thesis = next(i for i, line in enumerate(lines) if line.startswith("Thesis:"))
        assert lines[thesis + 1] == SYNTHETIC

    def test_companion_sentence(self) -> None:
        assert COMPANION in self.text
        assert "](https://manholam.com/research-paper.pdf)" in self.text
        assert "TODO(owner)" not in self.text

    def test_map_paths_exist(self) -> None:
        rows = self.map_rows()
        assert len(rows) == 11
        for _, _, modules, tests, figure in rows:
            found = re.findall(r"`([a-z_]+/[a-z_]+\.py)`", modules)
            assert found
            for rel in found:
                assert (ROOT / "src" / "weather_pm_quant" / rel).is_file(), rel
            for rel in re.findall(r"`(tests/[a-z_]+\.py)`", tests):
                assert (ROOT / rel).is_file(), rel
            for name in re.findall(r"[a-z_]+\.png", figure):
                assert (REPORTS / "figures" / name).is_file(), name

    def test_linked_files_exist(self) -> None:
        links = re.findall(r"\]\((?!https?:)([^)#]+)\)", self.text)
        assert links and all((ROOT / rel).exists() for rel in links)

    def test_wording(self) -> None:
        flat = " ".join(self.text.split())
        assert "pre-registered" not in flat
        assert "p < 1e-" not in flat
        hits = [m.start() for m in re.finditer("pre-specified", flat)]
        assert hits
        for i in hits:
            assert "no external registry" in flat[max(0, i - 200) : i + 200], flat[i : i + 80]

    def test_no_old_repo_name(self) -> None:
        git = shutil.which("git")
        if git is None or not (ROOT / ".git").exists():
            pytest.skip("not a git checkout")
        token = ("weather-prediction-" + "market-quant").encode()
        listed = subprocess.run(
            [git, "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True
        ).stdout
        names = [n.decode() for n in listed.split(b"\0") if n]
        assert [n for n in names if (ROOT / n).is_file() and token in (ROOT / n).read_bytes()] == []
