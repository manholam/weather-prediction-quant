"""Walk an ask ladder with a dollar stake or a number of contracts.

``walk_ladder`` charges a fee proportional to the price. ``buy_contracts`` and ``buy_stake``
charge the taker fee ``rate * p * (1 - p)`` per contract.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from weather_pm_quant.schemas import BookLevel


def walk_ladder(levels: Sequence[BookLevel], stake: float, fee_rate: float) -> tuple[float, float]:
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


@dataclass(frozen=True)
class LadderBuy:
    """A filled buy: ``cost`` is what was paid for ``contracts``, the taker ``fee`` included."""

    contracts: float
    average_price: float
    fee: float
    cost: float


@dataclass(frozen=True)
class NotEnoughDepth:
    """The ladder could not fill the order; it offers only ``available`` contracts."""

    available: float


def taker_fee(price: float, contracts: float, rate: float) -> float:
    """``rate * price * (1 - price)`` per contract bought."""
    return rate * price * (1.0 - price) * contracts


def _fill(takes: Sequence[tuple[float, float]], rate: float) -> LadderBuy:
    contracts = math.fsum(size for _, size in takes)
    paid = math.fsum(price * size for price, size in takes)
    fee = math.fsum(taker_fee(price, size, rate) for price, size in takes)
    return LadderBuy(contracts, paid / contracts, fee, paid + fee)


def buy_contracts(
    levels: Sequence[BookLevel], contracts: float, rate: float
) -> LadderBuy | NotEnoughDepth:
    """Buy ``contracts`` from ask ``levels`` (best first), paying the taker fee level by level."""
    if contracts <= 0.0:
        raise ValueError("contracts must be positive")
    remaining = contracts
    takes: list[tuple[float, float]] = []
    for level in levels:
        take = min(level.size, remaining)
        takes.append((level.price, take))
        remaining -= take
        if remaining <= 0.0:
            return _fill(takes, rate)
    return NotEnoughDepth(math.fsum(level.size for level in levels))


def buy_stake(levels: Sequence[BookLevel], stake: float, rate: float) -> LadderBuy | NotEnoughDepth:
    """Spend ``stake`` dollars, fee included, on ask ``levels`` (best first)."""
    if stake <= 0.0:
        raise ValueError("stake must be positive")
    remaining = stake
    takes: list[tuple[float, float]] = []
    for level in levels:
        unit = level.price + taker_fee(level.price, 1.0, rate)
        take = min(level.size, remaining / unit)
        takes.append((level.price, take))
        remaining -= take * unit
        if take < level.size:
            return _fill(takes, rate)
    return NotEnoughDepth(math.fsum(level.size for level in levels))
