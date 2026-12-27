"""Small hand-made Gamma events and CLOB books in the shape the public API returns."""

from __future__ import annotations

import json
from typing import Any

CITIES = {
    "nyc": ("°F", ["31°F or below", "32-33°F", "34-35°F", "36°F or higher"]),
    "chicago": ("°F", ["20°F or below", "21-22°F", "23-24°F", "25°F or higher"]),
    "london": ("°C", ["3°C or below", "4°C", "5°C", "6°C or higher"]),
}
QUOTES = [("", "0.04"), ("0.20", "0.24"), ("0.40", "0.45"), ("0.30", "0.33")]
FIRST_TIMESTAMP = 1_768_392_000_000  # 2026-01-14 12:00 UTC, in milliseconds


def event_and_books(city: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One event of four buckets and the YES-token book of each, the first without a bid."""
    markets, books = [], []
    for i, (label, (bid, ask)) in enumerate(zip(CITIES[city][1], QUOTES, strict=True)):
        yes, no = f"{city}-{i}-yes", f"{city}-{i}-no"
        markets.append(
            {
                "id": f"{city}-{i}",
                "groupItemTitle": label,
                "groupItemThreshold": str(i),
                "outcomes": json.dumps(["Yes", "No"]),
                "clobTokenIds": json.dumps([yes, no]),
            }
        )
        books.append(
            {
                "asset_id": yes,
                "timestamp": str(FIRST_TIMESTAMP + i),
                "bids": [{"price": bid, "size": "10"}] if bid else [],
                # deeper ask first, as the venue sends them
                "asks": [{"price": "0.99", "size": "1"}, {"price": ask, "size": "25"}],
                "tick_size": "0.01",
            }
        )
    event = {"slug": f"highest-temperature-in-{city}", "eventDate": "2026-01-15"}
    return {**event, "markets": markets}, books
