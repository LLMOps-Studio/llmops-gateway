"""Per-key limits: sliding-window requests per minute and a daily token budget.

Two implementations with one interface:

- ``ValkeyRateLimiter`` (``VALKEY_URL`` set): shared by all gateway
  replicas. Valkey speaks the Redis protocol, so the ``redis`` client is used.
- ``MemoryRateLimiter``: one process only; for tests and local development.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from datetime import UTC, datetime


class RateLimiter(ABC):
    WINDOW_S = 60.0

    @staticmethod
    def create(valkey_url: str | None) -> RateLimiter:
        """Valkey when a URL is given, else in-memory."""
        if valkey_url:
            return ValkeyRateLimiter(valkey_url)
        return MemoryRateLimiter()

    @staticmethod
    def today() -> str:
        return datetime.now(UTC).strftime("%Y%m%d")

    @abstractmethod
    async def hit(self, key: str, rpm: int) -> bool:
        """Record one request. Return False if the key is over its rpm."""

    @abstractmethod
    async def tokens_used(self, key: str) -> int:
        """Tokens that the key used today (UTC)."""

    @abstractmethod
    async def add_tokens(self, key: str, count: int) -> None:
        """Add the tokens of one finished request to today's total."""


class MemoryRateLimiter(RateLimiter):
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._tokens: dict[tuple[str, str], int] = defaultdict(int)
        self._lock = asyncio.Lock()

    async def hit(self, key: str, rpm: int) -> bool:
        now = time.monotonic()
        async with self._lock:
            window = self._hits[key]
            while window and now - window[0] >= self.WINDOW_S:
                window.popleft()
            if len(window) >= rpm:
                return False
            window.append(now)
            return True

    async def tokens_used(self, key: str) -> int:
        return self._tokens[(key, self.today())]

    async def add_tokens(self, key: str, count: int) -> None:
        if count > 0:
            self._tokens[(key, self.today())] += count


class ValkeyRateLimiter(RateLimiter):
    TOKEN_TTL_S = 2 * 86400

    def __init__(self, url: str) -> None:
        import redis.asyncio as redis  # Valkey is Redis-protocol compatible

        self._client = redis.from_url(url, decode_responses=True)

    async def hit(self, key: str, rpm: int) -> bool:
        now = time.time()
        window_key = f"rl:{key}"
        member = f"{now}:{uuid.uuid4().hex[:8]}"
        async with self._client.pipeline(transaction=True) as pipe:
            pipe.zremrangebyscore(window_key, 0, now - self.WINDOW_S)
            pipe.zcard(window_key)
            pipe.zadd(window_key, {member: now})
            pipe.expire(window_key, int(self.WINDOW_S) + 5)
            _, count, _, _ = await pipe.execute()
        if count >= rpm:
            # A rejected request does not count against the window.
            await self._client.zrem(window_key, member)
            return False
        return True

    async def tokens_used(self, key: str) -> int:
        value = await self._client.get(self._token_key(key))
        return int(value or 0)

    async def add_tokens(self, key: str, count: int) -> None:
        if count <= 0:
            return
        token_key = self._token_key(key)
        async with self._client.pipeline(transaction=True) as pipe:
            pipe.incrby(token_key, count)
            pipe.expire(token_key, self.TOKEN_TTL_S)
            await pipe.execute()

    def _token_key(self, key: str) -> str:
        return f"tok:{key}:{self.today()}"


class TokenEstimator:
    """Approximate token count (about 4 characters per token).

    Used only for the input-size check before the upstream call. Budgets
    count the real usage that the upstream reports.
    """

    CHARS_PER_TOKEN = 4

    @classmethod
    def estimate(cls, text: str) -> int:
        if not text:
            return 0
        return max(1, len(text) // cls.CHARS_PER_TOKEN)
