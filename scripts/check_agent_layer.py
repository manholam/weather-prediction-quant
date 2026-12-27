"""Check that the agent files are the expected ones and that what they refer to exists.

Rules: only the named files are tracked under ``.claude/``; no agent file holds an absolute home
path; every repo path, test id and make target an agent file mentions exists; the frontmatter of
each skill and agent has the right name and a short description, and the reviewer is read-only.
Exit code 0 means no problem was found.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from collections.abc import Mapping, Set
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SKILLS = (
    ".claude/skills/lookahead-audit/SKILL.md",
    ".claude/skills/prereg-check/SKILL.md",
)
REVIEWER = ".claude/agents/result-reviewer.md"
CLAUDE_FILES = (*SKILLS, REVIEWER)
AGENT_FILES = ("CLAUDE.md", "docs/AGENT_WORKFLOW.md", *CLAUDE_FILES)
# Named in the agent files as the place where a later file will live.
PLANNED_PATHS = frozenset({"docs/ANALYSIS_PLAN.md"})
READ_ONLY_TOOLS = {"Read", "Grep", "Glob"}
MAX_DESCRIPTION = 250

_HOME = re.compile(r"/Users/|/home/|/root/|~/|\$HOME|[A-Za-z]:\\")
_CODE = re.compile(r"^```[^\n]*\n(.*?)^```|`([^`\n]+)`", re.MULTILINE | re.DOTALL)
_LINK = re.compile(r"\]\(([^)#\s]+)[^)]*\)")
_FILE_NAME = re.compile(r"[\w-][\w.-]*\.(?:md|py|toml|yml|json|lock|parquet)")
_PLACEHOLDER = re.compile(r"[<>*{}$|]")


def frontmatter(text: str) -> dict[str, str] | None:
    """The one-line ``key: value`` pairs between the opening ``---`` lines, or ``None``."""
    match = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    if match is None:
        return None
    pairs = (line.partition(":") for line in match.group(1).splitlines())
    return {key.strip(): value.strip() for key, _, value in pairs}


def frontmatter_problems(path: str, text: str) -> list[str]:
    meta = frontmatter(text)
    if meta is None:
        return [f"{path}: no frontmatter between --- lines"]
    found = []
    want = Path(path).parent.name if path in SKILLS else Path(path).stem
    if meta.get("name") != want:
        found.append(f"{path}: frontmatter name is {meta.get('name')!r}, expected {want!r}")
    description = meta.get("description", "")
    if not 0 < len(description) <= MAX_DESCRIPTION:
        found.append(
            f"{path}: description has {len(description)} characters, allowed 1 to {MAX_DESCRIPTION}"
        )
    if ": " in description or description[:1] in (">", "|"):
        found.append(f"{path}: description must be one plain YAML line without ': '")
    if path == REVIEWER:
        tools = {tool.strip() for tool in meta.get("tools", "").split(",")}
        if tools != READ_ONLY_TOOLS:
            found.append(f"{path}: tools must be exactly {', '.join(sorted(READ_ONLY_TOOLS))}")
    return found


def _code(text: str) -> list[str]:
    """Code spans and the lines of fenced blocks, without shell comments."""
    lines = [line for fence, span in _CODE.findall(text) for line in (fence or span).splitlines()]
    return [re.split(r"(?:^|\s)#", line)[0].strip() for line in lines]


def make_targets(makefile: str) -> set[str]:
    return set(re.findall(r"^([\w-]+):", makefile, re.MULTILINE))


def mentioned_targets(text: str) -> set[str]:
    found: set[str] = set()
    for line in _code(text):
        if line.startswith("make "):
            found.update(line.split()[1:])
    return found


def mentioned_references(text: str, top_level: Set[str]) -> set[str]:
    """Repo paths and test ids: anything under a top-level folder, and path-like code words."""
    folders = "|".join(re.escape(name) for name in sorted(top_level))
    found = {
        match.group(0).rstrip(".:/")
        for match in re.finditer(rf"(?<![\w./-])(?:{folders})/[\w./:-]*", text)
    }
    words = [word.strip(",;()\"'") for line in _code(text) for word in line.split()]
    for word in [*words, *_LINK.findall(text)]:
        if _PLACEHOLDER.search(word) or word.startswith(("-", "http", "origin/")):
            continue
        if "/" in word.strip("/") or word.endswith("/") or _FILE_NAME.fullmatch(word):
            found.add(word.rstrip("/"))
    return found


def test_id_exists(parts: list[str], source: str) -> bool:
    """Whether ``Class``, ``Class::test`` or ``test`` is defined in ``source``."""
    body: list[ast.stmt] = ast.parse(source).body
    for name in parts:
        for node in body:
            if isinstance(node, ast.ClassDef | ast.FunctionDef) and node.name == name:
                body = node.body
                break
        else:
            return False
    return True


def reference_problems(path: str, files: Mapping[str, str], tracked: Set[str]) -> list[str]:
    """Paths and test ids in ``path`` that do not exist. Links in ``docs/`` may use ``../``."""
    folders = {str(parent) for name in tracked for parent in Path(name).parents}
    top_level = {name.split("/")[0] for name in tracked if "/" in name}
    found = []
    for reference in sorted(mentioned_references(files[path], top_level)):
        name, *parts = reference.split("::")
        name = name.removeprefix("../")
        if name in PLANNED_PATHS:
            continue
        if name not in tracked and name not in folders:
            found.append(f"{path}: {name} is not a tracked file or folder")
        elif parts and not test_id_exists(parts, files.get(name, "")):
            found.append(f"{path}: test id {reference} does not exist")
    return found


def problems(files: Mapping[str, str], tracked: Set[str]) -> list[str]:
    """Every broken rule. ``files`` maps tracked text files to their contents."""
    found = [
        f"{name}: not an allowed file under .claude/"
        for name in sorted(tracked)
        if name.startswith(".claude/") and name not in CLAUDE_FILES
    ]
    targets = make_targets(files.get("Makefile", ""))
    for path in AGENT_FILES:
        if path not in files:
            found.append(f"{path}: missing or not tracked")
            continue
        text = files[path]
        for number, line in enumerate(text.splitlines(), 1):
            if _HOME.search(line):
                found.append(f"{path}:{number}: absolute home path")
        found += [
            f"{path}: make target {name!r} does not exist"
            for name in sorted(mentioned_targets(text) - targets)
        ]
        found += reference_problems(path, files, tracked)
        if path in CLAUDE_FILES:
            found += frontmatter_problems(path, text)
    return found


def load(repo: Path) -> tuple[dict[str, str], set[str]]:
    """Contents of the files the rules read, and the paths tracked in ``repo``."""
    listing = subprocess.run(
        ["git", "ls-files", "-z"], cwd=repo, check=True, capture_output=True, text=True
    )
    tracked = {name for name in listing.stdout.split("\0") if name}
    wanted = {n for n in tracked if n in AGENT_FILES or n == "Makefile" or n.startswith("tests/")}
    return {
        n: (repo / n).read_text(encoding="utf-8")
        for n in wanted
        if n.endswith((".md", ".py", "Makefile")) and (repo / n).is_file()
    }, tracked


def main() -> int:
    found = problems(*load(REPO))
    for line in found:
        print(f"agent layer: {line}", file=sys.stderr)
    if not found:
        print(f"agent layer: {len(AGENT_FILES)} files checked, no problems")
    return 1 if found else 0


if __name__ == "__main__":
    raise SystemExit(main())
