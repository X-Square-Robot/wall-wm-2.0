"""Per-episode state, keyed by session, released on session end.

This is a different lifetime from a shape- or bucket-keyed compilation cache
(CUDA graphs, static KV buffers): those are reused *across* episodes and must
outlive any one session, so they do not belong in here, and a session's
entry must never be looked up by shape. Mixing the two either forces a
recapture on every episode or leaks one episode's state into another's.

Values are held opaquely -- this module has no notion of what a tensor is,
so it never imports torch and stays safe for an import-time-torch-free
execution track to depend on.
"""

from __future__ import annotations

import logging

import time
from collections import OrderedDict
from typing import Any, Callable, Hashable

_MISSING = object()

logger = logging.getLogger(__name__)


class SessionStateStore:
    """Get-or-create, explicit release, and LRU+TTL eviction by session key."""

    def __init__(
        self,
        *,
        max_sessions: int = 128,
        ttl_seconds: float = 600.0,
        time_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(max_sessions, bool) or not isinstance(max_sessions, int) or max_sessions < 1:
            raise ValueError(f"max_sessions must be a positive integer, got {max_sessions!r}")
        if isinstance(ttl_seconds, bool) or not isinstance(ttl_seconds, (int, float)) or ttl_seconds <= 0:
            raise ValueError(f"ttl_seconds must be a positive number, got {ttl_seconds!r}")
        self._max_sessions = max_sessions
        self._ttl_seconds = float(ttl_seconds)
        self._time_fn = time_fn
        self._entries: "OrderedDict[Hashable, tuple[Any, float]]" = OrderedDict()

    def get_or_create(self, session_key: Hashable, factory: Callable[[], Any]) -> Any:
        """Return the session's value, creating it with ``factory`` on first use."""

        now = self._time_fn()
        self._evict_expired(now)
        entry = self._entries.get(session_key, _MISSING)
        if entry is not _MISSING:
            value, _ = entry
            self._entries[session_key] = (value, now)
            self._entries.move_to_end(session_key)
            return value
        value = factory()
        self._entries[session_key] = (value, now)
        self._evict_lru()
        return value

    def release(self, session_key: Hashable) -> None:
        """Drop a session's entry, if any, releasing its last reference."""

        self._entries.pop(session_key, None)

    def evict_expired(self) -> None:
        """Drop every entry idle for longer than ``ttl_seconds``.

        ``get_or_create`` already does this lazily on every call; expose it
        for a caller that wants to sweep a store no session is touching.
        """

        self._evict_expired(self._time_fn())

    def _evict_expired(self, now: float) -> None:
        expired = [
            key
            for key, (_, last_used) in self._entries.items()
            if now - last_used > self._ttl_seconds
        ]
        for key in expired:
            # Loud, not silent: an evicted session's next request starts
            # from a fresh state (for vga_mot: a new video prefill with no
            # history), which a caller mid-episode never asked for.
            logger.warning(
                "session %r evicted after > %.0fs idle; its next request will "
                "start from fresh state", key, self._ttl_seconds,
            )
            del self._entries[key]

    def _evict_lru(self) -> None:
        while len(self._entries) > self._max_sessions:
            key, _ = self._entries.popitem(last=False)
            logger.warning(
                "session %r evicted (more than max_sessions=%d live sessions); "
                "its next request will start from fresh state", key, self._max_sessions,
            )

    def __contains__(self, session_key: Hashable) -> bool:
        return session_key in self._entries

    def __len__(self) -> int:
        return len(self._entries)


__all__ = ["SessionStateStore"]
