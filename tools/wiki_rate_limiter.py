"""Process-wide Wikipedia rate limiter for sync/threaded tool calls.

Two mechanisms:
  1. Cooldown breaker: on 429, read Retry-After and block new network wiki
     requests until cooldown expires.
  2. Concurrency cap: threading semaphore limiting in-flight wiki requests.
"""

from __future__ import annotations

import logging
import threading
import time
from email.utils import parsedate_to_datetime
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_DEFAULT_WIKI_CONCURRENCY = 1
_DEFAULT_FALLBACK_COOLDOWN = 5.0
_MAX_COOLDOWN = 120.0


class WikiRateLimiter:
    """Singleton-style limiter for Wikipedia API calls."""

    def __init__(self, max_concurrent: int = _DEFAULT_WIKI_CONCURRENCY):
        max_concurrent = max(1, int(max_concurrent))
        self.semaphore = threading.BoundedSemaphore(max_concurrent)
        self._max_concurrent = max_concurrent

        self._cooldown_until: float = 0.0
        self._lock = threading.Lock()
        self._consecutive_429s: int = 0
        self._total_429s: int = 0

    def in_cooldown(self) -> bool:
        return time.monotonic() < self._cooldown_until

    def cooldown_error_message(self) -> str:
        remaining = max(0.0, self._cooldown_until - time.monotonic())
        return (
            f"[Wiki rate-limited] Cooling down for {remaining:.1f}s "
            f"after HTTP 429. Total 429s this run: {self._total_429s}"
        )

    def enter_cooldown(self, response: Any) -> None:
        wait = self._parse_retry_after(response)
        with self._lock:
            self._consecutive_429s += 1
            self._total_429s += 1
            if wait is None:
                wait = min(
                    _DEFAULT_FALLBACK_COOLDOWN * (2 ** (self._consecutive_429s - 1)),
                    _MAX_COOLDOWN,
                )
            else:
                wait = min(wait, _MAX_COOLDOWN)

            new_deadline = time.monotonic() + wait
            if new_deadline > self._cooldown_until:
                self._cooldown_until = new_deadline

            logger.warning(
                "Wiki 429 #%d (consecutive %d) — cooling down %.1fs",
                self._total_429s,
                self._consecutive_429s,
                wait,
            )

    def clear_consecutive(self) -> None:
        with self._lock:
            self._consecutive_429s = 0

    def stats(self) -> Dict[str, Any]:
        return {
            "total_429s": self._total_429s,
            "consecutive_429s": self._consecutive_429s,
            "in_cooldown": self.in_cooldown(),
            "cooldown_remaining_s": max(0.0, self._cooldown_until - time.monotonic()),
            "max_concurrent": self._max_concurrent,
        }

    @staticmethod
    def _parse_retry_after(response: Any) -> Optional[float]:
        header_val: Optional[str] = None
        try:
            headers = getattr(response, "headers", {})
            header_val = headers.get("Retry-After") or headers.get("retry-after")
        except Exception:
            header_val = None

        if header_val is None:
            return None

        try:
            return max(0.0, float(header_val))
        except ValueError:
            pass

        try:
            dt = parsedate_to_datetime(header_val)
            delta = dt.timestamp() - time.time()
            return max(0.0, delta)
        except Exception:
            return None


wiki_limiter = WikiRateLimiter(max_concurrent=_DEFAULT_WIKI_CONCURRENCY)

