"""Per-provider pacing: at most ``rpm`` request starts per minute.

Free API tiers (for example Groq) refuse requests over a per-minute limit
with 429. Retries after the 429 make long, unequal waits; pacing spaces the
requests before they leave the gateway, so the provider does not refuse
them. Each request takes the next free start time, ``60 / rpm`` seconds
after the previous one, and waits until then.

- ``ValkeyPacer`` (``VALKEY_URL`` set): one schedule for all replicas.
- ``MemoryPacer``: one process only; for tests and local development.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Any


class ProviderPacer(ABC):
    @staticmethod
    def create(valkey_url: str | None) -> ProviderPacer:
        if valkey_url:
            return ValkeyPacer.from_url(valkey_url)
        return MemoryPacer()

    async def wait_turn(
        self, provider: str, rpm: int, max_wait_s: float
    ) -> float | None:
        """Wait for the next start time of ``provider``; return the wait.

        None: the next start time is more than ``max_wait_s`` away. The
        request takes no start time then.
        """
        delay_s = await self._reserve(provider, 60.0 / rpm, max_wait_s)
        if delay_s is None:
            return None
        if delay_s > 0:
            await asyncio.sleep(delay_s)
        return delay_s

    @abstractmethod
    async def _reserve(
        self, provider: str, interval_s: float, max_wait_s: float
    ) -> float | None:
        """Take the next start time; return the seconds until it."""


class MemoryPacer(ProviderPacer):
    def __init__(self) -> None:
        self._next_start: dict[str, float] = {}

    async def _reserve(
        self, provider: str, interval_s: float, max_wait_s: float
    ) -> float | None:
        now = time.monotonic()
        start = max(now, self._next_start.get(provider, now))
        if start - now > max_wait_s:
            return None
        self._next_start[provider] = start + interval_s
        return start - now


class ValkeyPacer(ProviderPacer):
    """One key per provider: the next free start time in milliseconds.

    One Lua script reads, checks and moves the start time, so two replicas
    cannot take the same start time.
    """

    RESERVE = """
    local now = tonumber(ARGV[1])
    local start = math.max(now, tonumber(redis.call('GET', KEYS[1]) or now))
    if start - now > tonumber(ARGV[3]) then
      return -1
    end
    redis.call('SET', KEYS[1], start + tonumber(ARGV[2]), 'PX', ARGV[4])
    return start - now
    """

    def __init__(self, client: Any) -> None:
        self._client = client
        self._reserve_script = client.register_script(self.RESERVE)

    @classmethod
    def from_url(cls, url: str) -> ValkeyPacer:
        import redis.asyncio as redis  # Valkey is Redis-protocol compatible

        return cls(redis.from_url(url, decode_responses=True))

    async def _reserve(
        self, provider: str, interval_s: float, max_wait_s: float
    ) -> float | None:
        interval_ms = int(interval_s * 1000)
        max_wait_ms = int(max_wait_s * 1000)
        delay_ms = await self._reserve_script(
            keys=[f"pace:{provider}"],
            args=[
                int(time.time() * 1000),
                interval_ms,
                max_wait_ms,
                max_wait_ms + interval_ms + 1000,
            ],
        )
        delay_ms = int(delay_ms)
        return None if delay_ms < 0 else delay_ms / 1000
