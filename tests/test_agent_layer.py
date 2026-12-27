"""The agent-file checker and the .gitignore allowlist."""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
layer = importlib.import_module("check_agent_layer")

SKILL = layer.SKILLS[0]


def _files() -> dict[str, str]:
    """A small set of files that breaks no rule."""
    files = {
        "Makefile": "check-all:\n\ttrue\n",
        "tests/test_a.py": "class TestA:\n    def test_one(self): ...\n\ndef test_two(): ...\n",
        "CLAUDE.md": "Run `make check-all`. See tests/test_a.py::TestA::test_one.\n",
        "docs/AGENT_WORKFLOW.md": "[rules](../CLAUDE.md), `tests/`, docs/ANALYSIS_PLAN.md.\n",
        "docs/ANALYSIS_PLAN.md": "The plan.\n",
        layer.REVIEWER: "---\nname: result-reviewer\ndescription: Reviews.\n"
        "tools: Read, Grep, Glob\n---\nBody\n",
    }
    for path in layer.SKILLS:
        files[path] = f"---\nname: {Path(path).parent.name}\ndescription: Use it.\n---\nBody\n"
    return files


def _problems(files: dict[str, str], *extra: str) -> list[str]:
    found: list[str] = layer.problems(files, {*files, *extra})
    return found


def test_a_good_layer_has_no_problems() -> None:
    assert _problems(_files()) == []


def test_the_committed_layer_has_no_problems(capsys: pytest.CaptureFixture[str]) -> None:
    assert layer.main() == 0, capsys.readouterr().err


def test_an_unexpected_file_under_claude_is_reported() -> None:
    assert _problems(_files(), ".claude/settings.local.json") == [
        ".claude/settings.local.json: not an allowed file under .claude/"
    ]


def test_a_missing_agent_file_is_reported() -> None:
    files = _files()
    del files[SKILL]
    assert _problems(files) == [f"{SKILL}: missing or not tracked"]


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("Look in /Users/someone/notes", "absolute home path"),
        ("Look in ~/notes", "absolute home path"),
        ("Run `make nothing`", "make target 'nothing' does not exist"),
        ("```\nmake check-all  # fine\nmake nothing\n```", "make target 'nothing'"),
        ("See tests/test_b.py.", "tests/test_b.py is not a tracked"),
        ("See `other/thing.py`", "other/thing.py is not a tracked"),
        ("See `GONE.md`", "GONE.md is not a tracked"),
        ("See [x](gone/away.md)", "gone/away.md is not a tracked"),
        ("See tests/test_a.py::TestB", "test id tests/test_a.py::TestB does not"),
        ("See tests/test_a.py::TestA::test_two", "::test_two does not exist"),
    ],
)
def test_a_broken_mention_is_reported(line: str, message: str) -> None:
    files = _files()
    files["CLAUDE.md"] += line + "\n"
    found = _problems(files)
    assert len(found) == 1
    assert message in found[0]


def test_the_analysis_plan_must_be_tracked() -> None:
    files = _files()
    del files["docs/ANALYSIS_PLAN.md"]
    assert _problems(files) == [
        "docs/AGENT_WORKFLOW.md: docs/ANALYSIS_PLAN.md is not a tracked file or folder"
    ]


def test_prose_and_placeholders_are_not_mentions() -> None:
    files = _files()
    files["CLAUDE.md"] += (
        "We make mistakes and/or fixes. Run `git log -- <file>/x`, `tests/*.py`.\n"
    )
    assert _problems(files) == []


@pytest.mark.parametrize(
    ("path", "old", "new", "message"),
    [
        (SKILL, "name: ", "name: x", "expected 'lookahead-audit'"),
        (SKILL, "Use it.", "", "description has 0 characters"),
        (SKILL, "Use it.", "x" * 251, "description has 251 characters"),
        (SKILL, "Use it.", "Use: now", "one plain YAML line"),
        (SKILL, "---\n", "", "no frontmatter"),
        (layer.REVIEWER, "Glob", "Glob, Bash", "tools must be exactly"),
    ],
)
def test_bad_frontmatter_is_reported(path: str, old: str, new: str, message: str) -> None:
    files = _files()
    files[path] = files[path].replace(old, new)
    found = _problems(files)
    assert len(found) == 1
    assert message in found[0]


def test_gitignore_admits_only_the_named_files(tmp_path: Path) -> None:
    shutil.copy(REPO / ".gitignore", tmp_path)
    others = [
        ".claude/settings.local.json",
        ".claude/plans/a.md",
        ".claude/worktrees/w/CLAUDE.md",
        ".claude/skills/other/SKILL.md",
        ".claude/skills/prereg-check/notes.md",
        ".claude/agents/other.md",
    ]
    for name in [*layer.CLAUDE_FILES, *others]:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    listing = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-per-directory=.gitignore", ".claude"],
        cwd=tmp_path, check=True, capture_output=True, text=True,
    )  # fmt: skip
    assert set(listing.stdout.splitlines()) == set(layer.CLAUDE_FILES)
