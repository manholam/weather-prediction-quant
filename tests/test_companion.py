"""Companion registry, results file and report plumbing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from weather_pm_quant.companion.registry import DEMOS, CompanionSettings, Demo
from weather_pm_quant.companion.report import run_companion, write_companion


def _plot(res: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"png")


def _fake() -> Demo:
    return Demo("fake", lambda s: {"x": np.float64(1.5)}, _plot, "fake.png")


def test_run_companion_with_fake_demo() -> None:
    res = run_companion(demos=[_fake()])
    assert res == {"settings": res["settings"], "fake": {"x": 1.5}}
    assert res["settings"]["n_boot"] == CompanionSettings().n_boot


def test_write_companion_writes_json_and_figures(tmp_path: Path) -> None:
    path = write_companion(tmp_path, demos=[_fake()])
    assert json.loads(path.read_text())["fake"] == {"x": 1.5}
    assert (tmp_path / "figures" / "fake.png").is_file()


def test_scaled_settings_have_a_floor_and_keep_the_seed() -> None:
    s = CompanionSettings().scaled(0.01)
    assert (s.n_boot, s.mult_reps, s.max_null_reps) == (20, 20, 20)
    assert s.seed == CompanionSettings().seed and s.mult_cells == 500


def test_every_demo_runs_and_plots(tmp_path: Path) -> None:
    for demo in DEMOS:
        res = run_companion(CompanionSettings().scaled(0.1), demos=[demo])
        path = tmp_path / "figures" / demo.figure
        demo.plot(res[demo.key], path)
        assert path.stat().st_size > 0
