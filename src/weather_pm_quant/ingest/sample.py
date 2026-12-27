"""Shared facts of the committed data sample and its ``MANIFEST.json``.

The airport forecast files and GFS file times are built by ``ingest.airports``; the airport daily
maxima and the Polymarket slice were prepared outside this repository and are committed as files.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

OPENMETEO_LICENCE = (
    "Open-Meteo.com, CC BY 4.0 (https://open-meteo.com/en/licence), non-commercial free tier; "
    "upstream NOAA NCEP GFS (public domain). Daily maxima derived from hourly values."
)


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()
