"""Rate limit on abnormal interruptions.

A request that a worker started and that was then cancelled or abandoned by
its client before its charge was deducted is an abnormal interruption. Starting
and dropping requests over and over would hold GPU time without paying for it,
so a key (the user, or the client address while billing is off) that was
interrupted ``limit`` times within ``window`` seconds is refused until the
oldest of those leaves the window.
"""
import collections
import threading
import time
from typing import Optional


class InterruptionLimiter:
    def __init__(self, limit: int, window: float, max_keys: int = 10_000) -> None:
        self.limit, self.window, self.max_keys = int(limit), float(window), int(max_keys)
        self._events: dict[str, collections.deque] = {}
        self._lock = threading.Lock()

    def retry_after(self, key: str, now: Optional[float] = None) -> float:
        """Seconds until *key* may start a request again; 0 when it may now."""
        now = time.monotonic() if now is None else now
        with self._lock:
            events = self._events.get(key)
            if not events:
                return 0.0
            while events and now - events[0] >= self.window:
                events.popleft()
            if len(events) < self.limit:
                return 0.0
            return max(0.0, self.window - (now - events[0]))

    def record(self, key: str, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            if key not in self._events and len(self._events) >= self.max_keys:
                for stale in [k for k, ev in self._events.items()
                              if not ev or now - ev[-1] >= self.window]:
                    del self._events[stale]
            self._events.setdefault(key, collections.deque()).append(now)
