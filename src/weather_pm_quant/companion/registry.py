"""Registry of the companion demos and the Monte Carlo sizes they share."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from weather_pm_quant.companion import (
    control,
    edge_identity,
    market_skill,
    multiplicity,
    sizing,
    stale,
)


@dataclass(frozen=True)
class CompanionSettings:
    """Monte Carlo sizes and seed shared by the demos (all defaults are illustrative)."""

    n_boot: int = 500
    seed: int = 7
    mult_cells: int = 500
    mult_planted: int = 10
    mult_reps: int = 100
    max_null_reps: int = 2000

    def scaled(self, scale: float) -> CompanionSettings:
        """The same settings with the replicate counts multiplied by ``scale`` (minimum 20)."""

        def f(n: int) -> int:
            return max(20, round(n * scale))

        return CompanionSettings(
            n_boot=f(self.n_boot),
            seed=self.seed,
            mult_cells=self.mult_cells,
            mult_planted=self.mult_planted,
            mult_reps=f(self.mult_reps),
            max_null_reps=f(self.max_null_reps),
        )


@dataclass(frozen=True)
class Demo:
    """One companion demo: a results function, a plot function and its figure file name."""

    key: str  # top-level key in companion.json
    run: Callable[[CompanionSettings], dict[str, Any]]
    plot: Callable[[dict[str, Any], Path], None]
    figure: str  # file name under reports/figures/


DEMOS: list[Demo] = [
    Demo("multiplicity", multiplicity.run, multiplicity.plot, "multiplicity.png"),
    Demo("market_skill", market_skill.run, market_skill.plot, "market_skill.png"),
    Demo("edge_identity", edge_identity.run, edge_identity.plot, "edge_identity.png"),
    Demo("control", control.run, control.plot, "control.png"),
    Demo("sizing", sizing.run, sizing.plot, "sizing.png"),
    Demo("stale", stale.run, stale.plot, "stale.png"),
]
