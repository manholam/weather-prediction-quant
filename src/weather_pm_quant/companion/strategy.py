"""Generic planted-edge entry rule."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Floats = NDArray[np.float64]


def select_entries(
    model_p: Floats,
    ask: Floats,
    fee_rate: float,
    min_edge: float = 0.03,
    eligible: NDArray[np.bool_] | None = None,
) -> NDArray[np.intp]:
    """Indices where ``model_p - ask * (1 + fee_rate) > min_edge`` (and eligible).

    ``min_edge`` default is an illustrative round number.
    """
    mask = (model_p - ask * (1.0 + fee_rate)) > min_edge
    if eligible is not None:
        mask = mask & eligible
    return np.flatnonzero(mask).astype(np.intp)
