"""Minimal HTTP helpers shared by the live fetchers (injectable for offline tests)."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from typing import Any

import requests

TIMEOUT_S = 60
USER_AGENT = "weather-pm-quant/0.1 (research)"
GENERIC_USER_AGENT = "research-fetch/0.1"  # names no project or person
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
RETRY_ATTEMPTS = 5
RETRY_BACKOFF_S = 5.0

#: ``get(url, params) -> response`` -- ``requests.get``-compatible, replaced by fakes in tests.
Getter = Callable[[str, Mapping[str, Any] | None], requests.Response]


def default_get(url: str, params: Mapping[str, Any] | None = None) -> requests.Response:
    """GET ``url`` with a timeout and raise on HTTP errors."""
    resp = requests.get(url, params=params, timeout=TIMEOUT_S, headers={"User-Agent": USER_AGENT})
    resp.raise_for_status()
    return resp


def generic_get(
    url: str,
    params: Mapping[str, Any] | None = None,
    *,
    sleep: Callable[[float], None] = time.sleep,
) -> requests.Response:
    """``default_get`` with a generic User-Agent, retrying busy or failed requests with backoff."""
    for attempt in range(RETRY_ATTEMPTS):
        last = attempt == RETRY_ATTEMPTS - 1
        try:
            resp = requests.get(
                url, params=params, timeout=TIMEOUT_S, headers={"User-Agent": GENERIC_USER_AGENT}
            )
        except (requests.ConnectionError, requests.Timeout):
            if last:
                raise
        else:
            if resp.status_code not in RETRY_STATUS or last:
                resp.raise_for_status()
                return resp
        sleep(RETRY_BACKOFF_S * 2**attempt)
    raise AssertionError("unreachable")
