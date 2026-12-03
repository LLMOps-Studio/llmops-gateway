"""Per-key limits: sliding-window requests per minute and a daily token budget.

Two backends with one interface:

- ``ValkeyLimits`` (``VALKEY_URL`` set): shared by all gateway replicas.
  Valkey speaks the Redis protocol, so the ``redis`` client is used.
- ``MemoryLimits``: one process only; for tests and local development.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import defaultdict, deque
from datetime import UTC, datetime
from typing import Protocol

WINDOW_S = 60.0


def _day() -> str:
    return datetime.now(UTC).strftime("%Y%m%d")


class Limits(Protocol):
    async def hit(self, key: str, rpm: int) -> bool:
        """Record one request. Return False if the key is over its rpm."""

    async def tokens_used(self, key: str) -> int: ...

    async def add_tokens(self, key: str, n: int) -> None: ...


class MemoryLimits:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._tokens: dict[tuple[str, str], int] = defaultdict(int)
        self._lock = asyncio.Lock()

    async def hit(self, key: str, rpm: int) -> bool:
        now = time.monotonic()
        async with self._lock:
            q = self._hits[key]
            while q and now - q[0] >= WINDOW_S:
                q.popleft()
            if len(q) >= rpm:
                return False
            q.append(now)
            return True

    async def tokens_used(self, key: str) -> int:
        return self._tokens[(key, _day())]

    async def add_tokens(self, key: str, n: int) -> None:
        if n > 0:
            self._tokens[(key, _day())] += n


class ValkeyLimits:
    def __init__(self, url: str) -> None:
        import redis.asyncio as redis  # Valkey is Redis-protocol compatible

        self._r = redis.from_url(url, decode_responses=True)

    async def hit(self, key: str, rpm: int) -> bool:
        now = time.time()
        zkey = f"rl:{key}"
        member = f"{now}:{uuid.uuid4().hex[:8]}"
        async with self._r.pipeline(transaction=True) as p:
            p.zremrangebyscore(zkey, 0, now - WINDOW_S)
            p.zcard(zkey)
            p.zadd(zkey, {member: now})
            p.expire(zkey, int(WINDOW_S) + 5)
            _, count, _, _ = await p.execute()
        if count >= rpm:
            # Do not count a rejected request against the window.
            await self._r.zrem(zkey, member)
            return False
        return True

    async def tokens_used(self, key: str) -> int:
        v = await self._r.get(f"tok:{key}:{_day()}")
        return int(v or 0)

    async def add_tokens(self, key: str, n: int) -> None:
        if n <= 0:
            return
        tkey = f"tok:{key}:{_day()}"
        async with self._r.pipeline(transaction=True) as p:
            p.incrby(tkey, n)
            p.expire(tkey, 2 * 86400)
            await p.execute()


def make_limits(valkey_url: str | None) -> Limits:
    return ValkeyLimits(valkey_url) if valkey_url else MemoryLimits()


def estimate_tokens(text: str) -> int:
    """Approximate token count (about 4 characters per token).

    Used only for the input-size check before the upstream call. Budgets
    count the real usage that the upstream reports.
    """
    return max(1, len(text) // 4) if text else 0
