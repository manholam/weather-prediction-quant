# How agents are used here

Claude agents write and review much of the work in this repository. A human decides what is asked,
which data are used and what is published.

## The loop

1. **Human** picks the question and approves the data source.
2. **Author agent** writes the plan, code and tests, following [`CLAUDE.md`](../CLAUDE.md). It uses two
   skills:
   - [`lookahead-audit`](../.claude/skills/lookahead-audit/SKILL.md) traces each input to when it was
     known, and ends by naming or writing a test.
   - [`prereg-check`](../.claude/skills/prereg-check/SKILL.md) blocks the first run of a new test until
     its plan is committed.
3. **Reviewer agent** ([`result-reviewer`](../.claude/agents/result-reviewer.md)) starts without the
   author's conversation. It gets file paths and the question, and tries to refute the result.
4. **Author agent** fixes or answers each finding.
5. **Human** reads the result and the open findings, and decides whether to publish.

## What is enforced, and what is not

| Rule | Held by |
|---|---|
| Stored rows need `known_at_utc`; as-of reads hide later rows | code and tests |
| The skill study ignores rows published after the decision | tests |
| Those tests catch one planted look-ahead bug | CI, `scripts/planted_lookahead.py` |
| Agent files name only things that exist; no other file is tracked under `.claude/` | CI, `scripts/check_agent_layer.py` |
| The reviewer has no tool to edit files or run code | its tool list, applied by Claude Code |
| A new study reads through the store and gets a leak test | **the agent following instructions** |
| The plan is committed before the first run, and earlier looks are declared | **the agent following instructions**; git shows commit order only |
| The reviewer is not told the conclusion, and findings are answered | **the agent following instructions** |
| Results are reported whichever way they fall | **the agent, and the human who publishes** |

The planted bug proves that the tests catch that bug. It does not show that an AI audit would find it,
or that the tests would catch a different one. The reviewer is also a language model: it can miss errors
and share the author's blind spots, so its approval is not evidence that a result is right.

## See it working

- `make agent-check` runs both scripts. The second copies the repo to a temporary folder, breaks the
  as-of read there, and succeeds only if the tests fail. The working tree is not touched.
- In Claude Code, ask for `lookahead-audit` on `src/weather_pm_quant/forecast/skill.py`, or ask
  `result-reviewer` whether the EMOS forecast beats the raw GFS forecast out of sample.

## One real example

The result reviewer was asked to refute the market result. It reproduced the result independently
and found that no test would notice buckets in reversed order. The fix is
[`tests/test_market_asymmetric.py`](../tests/test_market_asymmetric.py).
