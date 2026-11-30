"""Polite HTTP with a browser TLS fingerprint (curl_cffi).

Drop-in copy from the fetch-web skill (assets/polite_http.py). Needs `curl_cffi`.

- impersonate="chrome", then "safari" on a 403 (some hosts accept only one of the two)
- one throttle per host, shared by every thread in the process
- 429 and 5xx back off: Retry-After (seconds or HTTP-date), else 5 s doubling to 120 s
- a Retry-After longer than max_wait raises RateLimited instead of sleeping
- no User-Agent override: impersonate sends the browser's own, matching its fingerprint
"""

import threading
import time
from email.utils import parsedate_to_datetime
from urllib.parse import urlparse

from curl_cffi import requests as cffi

RETRY_STATUS = {429, 500, 502, 503, 504}
FINGERPRINTS = ("chrome", "safari")

_lock = threading.Lock()
_next_slot: dict[str, float] = {}


class RateLimited(Exception):
    """The host asked for a longer pause than the caller allows."""


def _throttle(host: str, min_interval: float) -> None:
    """Reserve the next request slot for this host, so concurrent workers share one rate."""
    with _lock:
        now = time.monotonic()
        slot = max(now, _next_slot.get(host, 0.0))
        _next_slot[host] = slot + min_interval
    if slot > now:
        time.sleep(slot - now)


def _retry_after(value: str | None) -> float | None:
    if not value:
        return None
    if value.strip().isdigit():
        return float(value)
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - time.time())
    except (TypeError, ValueError):
        return None


def get(url: str, *, min_interval: float = 1.0, retries: int = 6, timeout: float = 40,
        max_wait: float = 300, proxies: dict | None = None, **kw) -> "cffi.Response":
    """GET with per-host throttle, fingerprint fallback and backoff. Raises on a final 4xx/5xx."""
    host = urlparse(url).hostname or ""
    delay = 5.0
    fp = 0
    for attempt in range(retries + 1):
        _throttle(host, min_interval)
        try:
            resp = cffi.get(url, impersonate=FINGERPRINTS[fp], timeout=timeout,
                            proxies=proxies, allow_redirects=True, **kw)
        except Exception:
            if attempt == retries:
                raise
            wait = delay
        else:
            if resp.status_code < 400:
                return resp
            if resp.status_code == 403 and fp + 1 < len(FINGERPRINTS):
                fp += 1
                continue
            if resp.status_code not in RETRY_STATUS or attempt == retries:
                resp.raise_for_status()
            wait = _retry_after(resp.headers.get("Retry-After"))
            wait = delay if wait is None else wait
            if wait > max_wait:
                raise RateLimited(f"{host} asks for {wait:.0f} s (max_wait {max_wait:.0f} s)")
        time.sleep(wait)
        delay = min(delay * 2, 120)
    raise RuntimeError("unreachable")
