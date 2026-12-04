"""Per-provider limit of in-flight requests.

Studio workers scale out (``--scale worker=N``), so a limit inside each
worker does not protect a provider: each worker keeps its own count. All
LLM calls pass through the gateway, so the gateway holds the limit.

- ``ValkeySlots`` (``VALKEY_URL`` set): one count for all gateway replicas.
- ``MemorySlots``: one process only; for tests and local development.

A request that gets no slot waits up to the provider's ``queue_timeout_s``
and then gets 429 with ``Retry-After``.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SlotLease:
    provider: str
    token: str
    waited_s: float


class ProviderSlots(ABC):
    # How often a waiting request checks again for a free slot.
    POLL_S = 0.05

    @staticmethod
    def create(valkey_url: str | None) -> ProviderSlots:
        if valkey_url:
            return ValkeySlots.from_url(valkey_url)
        return MemorySlots()

    async def acquire(
        self, provider: str, limit: int, timeout_s: float, lease_s: float
    ) -> SlotLease | None:
        """A slot of ``provider``, or None when none is free in ``timeout_s``.

        ``lease_s`` bounds how long a slot can stay taken: a replica that
        dies does not hold its slots for ever.
        """
        started = time.monotonic()
        token = uuid.uuid4().hex
        while True:
            if await self._try_take(provider, token, limit, lease_s):
                return SlotLease(provider, token, time.monotonic() - started)
            remaining = timeout_s - (time.monotonic() - started)
            if remaining <= 0:
                return None
            await self._wait(provider, min(remaining, self.POLL_S))

    @abstractmethod
    async def release(self, lease: SlotLease) -> None: ...

    @abstractmethod
    async def in_flight(self, provider: str) -> int: ...

    @abstractmethod
    async def _try_take(
        self, provider: str, token: str, limit: int, lease_s: float
    ) -> bool: ...

    async def _wait(self, provider: str, seconds: float) -> None:
        await asyncio.sleep(seconds)


class MemorySlots(ProviderSlots):
    def __init__(self) -> None:
        self._taken: dict[str, dict[str, float]] = defaultdict(dict)
        self._freed: dict[str, asyncio.Event] = defaultdict(asyncio.Event)

    async def release(self, lease: SlotLease) -> None:
        if self._taken[lease.provider].pop(lease.token, None) is not None:
            self._freed[lease.provider].set()

    async def in_flight(self, provider: str) -> int:
        self._expire(provider)
        return len(self._taken[provider])

    async def _try_take(
        self, provider: str, token: str, limit: int, lease_s: float
    ) -> bool:
        self._expire(provider)
        taken = self._taken[provider]
        if len(taken) >= limit:
            return False
        taken[token] = time.monotonic() + lease_s
        return True

    async def _wait(self, provider: str, seconds: float) -> None:
        # Wake at once when a slot is released, not at the next poll.
        freed = self._freed[provider]
        freed.clear()
        try:
            await asyncio.wait_for(freed.wait(), timeout=seconds)
        except TimeoutError:
            pass

    def _expire(self, provider: str) -> None:
        now = time.monotonic()
        taken = self._taken[provider]
        for token in [t for t, until in taken.items() if until <= now]:
            del taken[token]


class ValkeySlots(ProviderSlots):
    """A sorted set per provider: member = lease token, score = lease end.

    One Lua script drops ended leases, counts and takes a slot, so two
    replicas cannot both take the last slot.
    """

    TAKE = """
    redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ARGV[1])
    if redis.call('ZCARD', KEYS[1]) < tonumber(ARGV[3]) then
      redis.call('ZADD', KEYS[1], ARGV[2], ARGV[4])
      redis.call('PEXPIRE', KEYS[1], ARGV[5])
      return 1
    end
    return 0
    """

    def __init__(self, client: Any) -> None:
        self._client = client
        self._take = client.register_script(self.TAKE)

    @classmethod
    def from_url(cls, url: str) -> ValkeySlots:
        import redis.asyncio as redis  # Valkey is Redis-protocol compatible

        return cls(redis.from_url(url, decode_responses=True))

    async def release(self, lease: SlotLease) -> None:
        await self._client.zrem(self._key(lease.provider), lease.token)

    async def in_flight(self, provider: str) -> int:
        key = self._key(provider)
        await self._client.zremrangebyscore(key, "-inf", time.time())
        return int(await self._client.zcard(key))

    async def _try_take(
        self, provider: str, token: str, limit: int, lease_s: float
    ) -> bool:
        now = time.time()
        taken = await self._take(
            keys=[self._key(provider)],
            args=[now, now + lease_s, limit, token, int(lease_s * 1000) + 1000],
        )
        return bool(taken)

    @staticmethod
    def _key(provider: str) -> str:
        return f"cc:{provider}"
