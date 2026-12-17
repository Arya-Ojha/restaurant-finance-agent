from __future__ import annotations

import threading
import time
from collections import deque


class RateLimiter:
    """Small in-memory sliding-window limiter keyed by chat id (or any caller key).

    A max_requests of 0 disables limiting. This is intentionally process-local: it protects a
    single bot/API process from accidental floods or runaway loops, not a distributed cluster.
    """

    def __init__(self, max_requests: int, window_seconds: float = 60.0):
        self.max_requests = max(0, int(max_requests))
        self.window_seconds = float(window_seconds)
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.max_requests <= 0:
            return True
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            hits = self._hits.setdefault(str(key), deque())
            while hits and hits[0] <= cutoff:
                hits.popleft()
            if len(hits) >= self.max_requests:
                return False
            hits.append(now)
            # Bound memory if many unique chat ids hit the process.
            if len(self._hits) > 5000:
                for stale_key in [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]:
                    self._hits.pop(stale_key, None)
            return True
