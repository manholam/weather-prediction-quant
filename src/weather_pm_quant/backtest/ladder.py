"""Walk an ask ladder with a dollar stake."""

from __future__ import annotations

from collections.abc import Sequence

from weather_pm_quant.schemas import BookLevel


def walk_ladder(
    levels: Sequence[BookLevel], stake: float, fee_rate: float
) -> tuple[float, float]:
    """Contracts bought and cash spent (fee included) for ``stake`` dollars.

    Buys level by level at ``price * (1 + fee_rate)`` per contract. A stake larger than the whole
    ladder buys the whole book only; the unspent cash is not extrapolated.
    """
    remaining = max(stake, 0.0)
    contracts = 0.0
    spent = 0.0
    for lv in levels:
        if remaining <= 0.0:
            break
        unit = lv.price * (1.0 + fee_rate)
        take = min(lv.size, remaining / unit)
        cost = take * unit
        contracts += take
        spent += cost
        remaining -= cost
    return contracts, spent
