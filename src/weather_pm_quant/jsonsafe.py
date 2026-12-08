"""JSON-safe conversion of nested results (a leaf module: it imports no package code)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def clean_json(x: Any) -> Any:
    """Make a nested structure JSON-safe: numpy to Python, NaN to None, floats rounded."""
    if isinstance(x, dict):
        return {str(k): clean_json(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [clean_json(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean_json(x.tolist())
    if isinstance(x, np.generic):
        return clean_json(x.item())
    if isinstance(x, float):
        return None if math.isnan(x) or math.isinf(x) else round(x, 6)
    return x
