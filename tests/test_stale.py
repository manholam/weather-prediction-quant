"""Stale-quote cap: an age filter on the books a rule may select from."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from weather_pm_quant.backtest import stale
from weather_pm_quant.companion import stale as demo
from weather_pm_quant.companion.registry import CompanionSettings
from weather_pm_quant.companion.strategy import select_entries
from weather_pm_quant.synthetic.legs import LegPanel, LegPanelConfig, generate_legs


def _panel(stale_fraction: float = 0.2) -> LegPanel:
    return generate_legs(
        LegPanelConfig(seed=7, info_sd=0.6, stale_fraction=stale_fraction, stale_drift_sd=1.2)
    )


def test_fresh_mask_boundary() -> None:
    assert stale.fresh_mask([0.0, 30.0, 30.01], 30.0).tolist() == [True, True, False]


def test_cap_is_applied_before_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[NDArray[np.bool_] | None] = []

    def spy(*args: Any, **kwargs: Any) -> NDArray[np.intp]:
        calls.append(kwargs.get("eligible"))
        return select_entries(*args, **kwargs)

    monkeypatch.setattr(stale, "select_entries", spy)
    panel = _panel()
    res = stale.stale_study(panel, 30.0, 0.03, n_boot=20, seed=0)
    assert len(calls) == 2
    assert calls[0] is None
    assert calls[1] is not None
    assert np.array_equal(calls[1], stale.fresh_mask(panel.book_age_min, 30.0))
    capped = res["entries_capped"]
    assert capped.size > 0
    assert (panel.book_age_min[capped] <= 30.0).all()
    # A per-leg threshold gives the same set when the cap is applied afterwards.
    uncapped = res["entries_uncapped"]
    assert np.array_equal(capped, uncapped[panel.book_age_min[uncapped] <= 30.0])


def test_capped_entries_are_the_reference_entries_on_fresh_books() -> None:
    panel, reference = _panel(), _panel(0.0)
    capped = stale.stale_study(panel, 30.0, 0.03, n_boot=20, seed=0)["entries_capped"]
    ref = stale.stale_study(reference, 30.0, 0.03, n_boot=20, seed=0)
    fresh = stale.fresh_mask(panel.book_age_min, 30.0)
    assert np.array_equal(capped, ref["entries_uncapped"][fresh[ref["entries_uncapped"]]])
    assert np.array_equal(ref["entries_uncapped"], ref["entries_capped"])
    assert ref["phantom_uncapped"] == 0.0
    assert ref["n_stale_selected"] == 0
    assert ref["stale_hit"] is None and ref["stale_residual_ci"] is None


def test_executable_gap_is_the_book_gap_less_the_phantom() -> None:
    panel = _panel()
    res = stale.stale_study(panel, 30.0, 0.03, n_boot=20, seed=0)
    idx, rate = res["entries_uncapped"], panel.config.fee_rate
    expected = np.mean(panel.outcome[idx] - panel.fresh_ask[idx] * (1.0 + rate))
    assert res["gap_executable"] == pytest.approx(expected)
    assert res["gap_uncapped"] - res["gap_executable"] == pytest.approx(res["phantom_uncapped"])
    assert res["expected_uncapped"] - res["expected_executable"] == pytest.approx(
        res["phantom_uncapped"]
    )
    lo, hi = res["stale_move_all_legs_ci"]
    assert lo <= res["stale_move_all_legs"] <= hi


def test_phantom_edge_removed_by_cap() -> None:
    res = demo.run(CompanionSettings())
    assert res["phantom_uncapped"] > 0.01
    assert res["phantom_capped"] == 0.0
    assert abs(res["gap_capped"] - res["gap_oracle"]) <= 2.5 * res["gap_capped_se"]
    lo, hi = res["stale_residual_ci"]
    assert lo <= 0.0 <= hi
