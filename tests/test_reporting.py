"""Golden metrics, report, README, figures, page build and timing budget."""

from __future__ import annotations

import copy
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from weather_pm_quant.reporting import bench, golden
from weather_pm_quant.reporting.figures import FIGURES, write_figures
from weather_pm_quant.reporting.readme import main as readme_main
from weather_pm_quant.reporting.readme import (
    parse_pytest_passed,
    render_badges,
    render_blocks,
    replace_block,
)
from weather_pm_quant.reporting.render import (
    RESULT_COMMIT,
    RESULT_TEXT,
    p_text,
    plan_conclusion,
    render,
    values,
)
from weather_pm_quant.reporting.site import build_pages

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
PLAN = (ROOT / "docs" / "ANALYSIS_PLAN.md").read_text()
MARKDOWN_LINK = re.compile(r"\]\((?!https?:|#)([^)\s#]+)")


@pytest.fixture(scope="module")
def results() -> golden.Results:
    return golden.load_reports(REPORTS)


class TestGolden:
    def test_committed_results_match_the_golden_file(self) -> None:
        assert golden.check(REPORTS) == []

    def test_deviation_beyond_tolerance_is_reported(self, results: golden.Results) -> None:
        gold = json.loads((REPORTS / "golden_metrics.json").read_text())
        actual = golden.extract_metrics(results)
        actual["skill.crps.emos"] += 0.01  # tolerance is 1e-3
        problems = golden.compare(actual, gold)
        assert len(problems) == 1 and problems[0].startswith("skill.crps.emos")
        actual["skill.crps.emos"] -= 0.0095
        assert golden.compare(actual, gold) == []

    def test_missing_metric_is_reported(self, results: golden.Results) -> None:
        gold = json.loads((REPORTS / "golden_metrics.json").read_text())
        actual = golden.extract_metrics(results)
        del actual["skill.dm.mean_diff"]
        assert any("missing from the results" in p for p in golden.compare(actual, gold))
        assert any("golden file" in p for p in golden.compare(actual | {"new": 1.0}, gold))


class TestReport:
    def test_committed_report_is_the_rendering_of_the_committed_results(
        self, results: golden.Results
    ) -> None:
        assert (REPORTS / "REPORT.md").read_text() == render(results)

    def test_unfilled_placeholder_is_an_error(self, results: golden.Results) -> None:
        with pytest.raises(KeyError):
            render(results, template="x <<no_such_value>>")

    def test_numbers_come_from_the_results(self, results: golden.Results) -> None:
        changed = copy.deepcopy(results)
        changed["market"]["brier"]["market"] = 0.123456
        assert values(changed)["brier_market"] == "0.123"

    @pytest.mark.parametrize(
        ("interval", "row"),
        [
            ([-0.2, -0.1], "Interval below zero"),
            ([-0.1, 0.1], "Interval includes zero"),
            ([0.1, 0.2], "Interval above zero"),
        ],
    )
    def test_conclusion_is_the_plans_row_word_for_word(
        self, interval: list[float], row: str
    ) -> None:
        got_row, conclusion = plan_conclusion(interval, PLAN)
        assert got_row == row
        assert conclusion.endswith(".")
        assert f"| {row} | {conclusion[:-1]} |" in PLAN

    def test_the_report_carries_the_conclusion_that_applies(self, results: golden.Results) -> None:
        low, _ = results["market"]["primary_test"]["hac_ci_95"]
        assert low > 0
        text = (REPORTS / "REPORT.md").read_text()
        assert plan_conclusion(results["market"]["primary_test"]["hac_ci_95"], PLAN)[1] in text

    def test_a_plan_without_the_row_is_an_error(self) -> None:
        with pytest.raises(ValueError, match="no conclusion"):
            plan_conclusion([0.1, 0.2], "no table")

    def test_wording_that_the_results_must_support(self, results: golden.Results) -> None:
        market = results["market"]
        # "clearly lost", "larger than the smallest detectable" and "larger stakes"
        assert market["primary_test"]["hac_ci_95"][0] > 0
        test = market["primary_test"]
        assert test["mean_diff_emos_minus_market"] > test["minimum_detectable_difference"]
        kelly = market["kelly"]
        assert kelly["mean_stake_share_joint"] > kelly["mean_stake_share_separate"]
        low, high = market["five_contract_rule"]["gap_ci_95"]
        assert low < 0 < high

    def test_p_text_floor(self) -> None:
        assert p_text(2e-14) == "p < 0.001"
        assert p_text(0.0123) == "p = 0.012"


class TestFigures:
    def test_every_figure_is_written(self, results: golden.Results, tmp_path: Path) -> None:
        write_figures(results, tmp_path)
        assert {p.name for p in tmp_path.iterdir()} == set(FIGURES)
        assert all(p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for p in tmp_path.iterdir())
        assert {p.name for p in (REPORTS / "figures").iterdir()} == set(FIGURES)


class TestSite:
    def test_pages_artifact_has_every_image_it_shows(self, tmp_path: Path) -> None:
        out = build_pages(tmp_path / "site")
        build_pages(tmp_path / "site")  # a second build replaces the first
        html = (out / "index.html").read_text()
        images = re.findall(r'<img src="([^"]+)"', html)
        assert {Path(i).name for i in images} == set(FIGURES)
        assert all((out / rel).is_file() for rel in images)

    def test_make_site_builds_into_the_folder_the_workflows_publish(self) -> None:
        recipe = (ROOT / "Makefile").read_text().split("\nsite:\n")[1].split("\n")[0]
        assert recipe.strip() == "uv run python -m weather_pm_quant.reporting.site"
        for name in ("ci.yml", "pages.yml"):
            workflow = (ROOT / ".github" / "workflows" / name).read_text()
            assert "- run: make site\n      - run: test -f build/site/index.html\n" in workflow


class TestBenchmark:
    def test_steps_are_timed_and_judged(self) -> None:
        ran: list[str] = []
        timings = bench.time_steps([("a", lambda: ran.append("a"))])
        assert ran == ["a"] and timings[0][0] == "a"
        assert bench.over_budget(timings) == []
        assert bench.over_budget([("a", 100.0), ("b", 100.0)]) == ["a", "b", "total"]


class TestBadges:
    def test_render_badges_rounds_coverage_down(self) -> None:
        block = render_badges(312, 91.99)
        assert "https://img.shields.io/badge/tests-312%20passed-brightgreen" in block
        assert "https://img.shields.io/badge/coverage-91%25-brightgreen" in block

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


def _tracked(pattern: str) -> list[Path]:
    git = shutil.which("git")
    if git is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    listed = subprocess.run(
        [git, "ls-files", "-z", "--", pattern], cwd=ROOT, capture_output=True, check=True
    ).stdout
    return [ROOT / n.decode() for n in listed.split(b"\0") if n]


class TestReadme:
    text = (ROOT / "README.md").read_text()

    def map_rows(self) -> list[list[str]]:
        section = self.text.split("## Paper section")[1].split("\n## ")[0]
        rows = [line for line in section.splitlines() if line.startswith("| §")]
        return [[cell.strip() for cell in row.strip("|").split("|")] for row in rows]

    def test_readme_blocks_equal_the_rendering(self, results: golden.Results) -> None:
        assert render_blocks(results, self.text) == self.text

    def test_results_command_rewrites_the_blocks(self, tmp_path: Path) -> None:
        readme = tmp_path / "README.md"
        readme.write_text(
            "<!-- answer:start -->\nstale\n<!-- answer:end -->\n"
            "<!-- results:start -->\nstale\n<!-- results:end -->\n"
            "| An [analysis plan published before the result](x) | stale |\n"
        )
        readme_main(["results"], readme)
        assert "stale\n" not in readme.read_text()
        assert "**The market won.**" in readme.read_text()

    def test_thesis_comes_first_and_the_answer_is_plain(self) -> None:
        flat = " ".join(self.text.split())
        assert (
            "Every claim is tested on real public data, using only what was known at the time, "
            "and reported whichever way it falls." in flat
        )
        assert "Polymarket prices?** No:" in flat

    def test_companion_sentence_and_links(self) -> None:
        assert "Companion code to the working paper *Edge or Noise at Small n*." in self.text
        for url in (
            "https://manholam.com/research-paper.pdf",
            "https://manholam.com/research/paper",
            "https://manholam.com/research/weather-markets",
            "https://manholam.com",
        ):
            assert f"]({url})" in self.text, url
        assert "TODO(owner)" not in self.text

    def test_map_paths_exist(self) -> None:
        rows = self.map_rows()
        assert len(rows) == 8
        for _, _, modules, tests in rows:
            found = re.findall(r"`([a-z_]+/[a-z_]+\.py)`", modules)
            assert found
            for rel in found:
                assert (ROOT / "src" / "weather_pm_quant" / rel).is_file(), rel
            for rel in re.findall(r"`(tests/[a-z_]+\.py)`", tests):
                assert (ROOT / rel).is_file(), rel

    def test_claim_table_paths_exist(self) -> None:
        section = self.text.split("## Claim, code, test")[1].split("\n## ")[0]
        paths = re.findall(r"`([a-zA-Z_./]+\.(?:py|md))`", section)
        assert len(paths) > 20
        for rel in paths:
            assert (ROOT / rel).is_file() or (ROOT / "src" / "weather_pm_quant" / rel).is_file()

    def test_relative_links_resolve_in_every_markdown_file(self) -> None:
        checked = 0
        for path in _tracked("*.md"):
            # The report template's links are relative to where the report is written.
            base = REPORTS if path.name == "report_template.md" else path.parent
            for link in MARKDOWN_LINK.findall(path.read_text()):
                assert (base / link).exists(), f"{path.name}: {link}"
                checked += 1
        assert checked > 10

    def test_wording(self) -> None:
        flat = " ".join(self.text.split())
        assert "pre-registered" not in flat
        assert "p < 1e-" not in flat
        assert "analysis plan published before the result" in flat
        assert "commit/17b2238" in flat

    @pytest.mark.parametrize("name", ["README.md", "reports/REPORT.md"])
    def test_the_plan_claim_is_qualified(self, name: str) -> None:
        flat = " ".join((ROOT / name).read_text().split())
        hits = [m.start() for m in re.finditer("published before the result", flat)]
        assert hits
        for i in hits:
            assert "self-declared" in flat[i : i + 200], flat[i : i + 80]

    def test_the_result_commit_is_named(self) -> None:
        assert re.fullmatch(r"RESULT_COMMIT|[0-9a-f]{7}", RESULT_COMMIT)
        for name in ("README.md", "reports/REPORT.md"):
            assert RESULT_TEXT in (ROOT / name).read_text(), name

    def test_the_plan_row_is_required(self, results: golden.Results) -> None:
        with pytest.raises(ValueError, match="analysis plan"):
            render_blocks(results, self.text.replace("| An [analysis plan", "| A plan"))

    def test_no_old_repo_name(self) -> None:
        token = ("weather-prediction-" + "market-quant").encode()
        names = _tracked(".")
        assert [n for n in names if n.is_file() and token in n.read_bytes()] == []
