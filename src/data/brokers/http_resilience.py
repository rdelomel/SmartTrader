"""Shared HTTP resilience for broker clients.

Why this exists (2026-12-20): OANDA's practice API spent a Sunday answering
520 (Cloudflare could not reach the origin) and dropping connections, and
Alpaca paper dropped connections too. The engine polls every 60s, so a
broker-side outage turned into an all-day log flood: every poll retried at
the urllib3 layer (a WARNING per attempt), then logged a full ERROR, forever,
with no backoff between polls and no timeout on most requests.

Rules here:
- Retry idempotent reads (GET) only. Orders are POST/PUT/DELETE and must
  never be replayed automatically.
- Retry the statuses a sick gateway actually returns, including 520/522/524
  (previously missing, so every 520 surfaced immediately as an ERROR).
- Every request gets a timeout; a hung socket must not stall the engine.
- A circuit breaker stops polling a dead broker: after a few consecutive
  read failures, reads are skipped for a cooldown that doubles up to a cap,
  then a single trial read decides whether it has recovered.
"""

import re
import time
from typing import Callable, Iterable, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# 429 + the 5xx family gateways return when the origin is unreachable.
# 520/522/524 are Cloudflare's "origin error / connection timed out" codes;
# OANDA practice sits behind Cloudflare and returned 520 all day 2026-12-20.
RETRY_STATUS = (429, 500, 502, 503, 504, 520, 522, 524)

DEFAULT_TIMEOUT = (5, 20)  # (connect, read) seconds


def make_retry(total: int = 3, backoff_factor: float = 1.0) -> Retry:
    """Retry policy for broker reads: GET only, real backoff, honour Retry-After."""
    return Retry(
        total=total,
        connect=total,
        read=total,
        status=total,
        backoff_factor=backoff_factor,
        backoff_max=30,
        status_forcelist=RETRY_STATUS,
        allowed_methods=frozenset(['GET']),
        respect_retry_after_header=True,
        raise_on_status=False,
    )


class TimeoutSession(requests.Session):
    """Session that applies a default timeout to every request."""

    def request(self, method, url, **kwargs):  # noqa: D102 - see class docstring
        kwargs.setdefault('timeout', DEFAULT_TIMEOUT)
        return super().request(method, url, **kwargs)


def resilient_session(headers: Optional[dict] = None) -> TimeoutSession:
    """A session with GET retry/backoff and a default timeout."""
    session = TimeoutSession()
    adapter = HTTPAdapter(max_retries=make_retry(), pool_connections=4, pool_maxsize=8)
    session.mount('https://', adapter)
    session.mount('http://', adapter)
    if headers:
        session.headers.update(headers)
    return session


class CircuitBreaker:
    """Stop polling a broker that keeps failing; probe again after a cooldown.

    Closed -> (threshold consecutive failures) -> open for base_cooldown,
    doubling on each failed probe up to max_cooldown. A success at any point
    closes it and resets the cooldown.
    """

    def __init__(self, threshold: int = 3, base_cooldown: float = 60.0,
                 max_cooldown: float = 900.0, clock: Callable[[], float] = time.monotonic):
        self.threshold = threshold
        self.base_cooldown = base_cooldown
        self.max_cooldown = max_cooldown
        self._clock = clock
        self.consecutive_failures = 0
        self.cooldown = base_cooldown
        self.open_until: Optional[float] = None

    @property
    def is_open(self) -> bool:
        return self.open_until is not None and self._clock() < self.open_until

    def allow(self) -> bool:
        """True if a read may be attempted now (closed, or cooldown elapsed)."""
        return not self.is_open

    def seconds_remaining(self) -> float:
        if self.open_until is None:
            return 0.0
        return max(0.0, self.open_until - self._clock())

    def record_success(self) -> bool:
        """Note a successful read. Returns True if this closed an open circuit."""
        was_open = self.open_until is not None
        self.consecutive_failures = 0
        self.cooldown = self.base_cooldown
        self.open_until = None
        return was_open

    def record_failure(self) -> bool:
        """Note a failed read. Returns True if this (re)opened the circuit."""
        self.consecutive_failures += 1
        if self.consecutive_failures < self.threshold:
            return False
        # First opening uses base_cooldown; a failed probe after a cooldown
        # doubles it (capped), so an all-day outage is probed at most every
        # max_cooldown instead of every engine cycle.
        if self.open_until is not None:
            self.cooldown = min(self.cooldown * 2, self.max_cooldown)
        self.open_until = self._clock() + self.cooldown
        return True


_ACCOUNT_IN_URL = re.compile(r'(/accounts/)[^/\s\'"]+')
_BEARER = re.compile(r'(Bearer\s+)[^\s\'"]+', re.IGNORECASE)


def redact_error(message: object, secrets: Iterable[object] = ()) -> str:
    """Error text safe to log: no account IDs in URLs, no tokens/keys."""
    text = str(message)
    text = _ACCOUNT_IN_URL.sub(r'\1***', text)
    text = _BEARER.sub(r'\1***', text)
    for secret in secrets:
        if secret:
            text = text.replace(str(secret), '***')
    return text
