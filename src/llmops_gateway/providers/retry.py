"""Waits and sends again when a provider answers 429 or a short 5xx.

Free API tiers (Groq, OpenRouter) limit requests per minute. An evaluation
sends many requests in a short time, so a 429 is normal and not an error of
the request. The provider tells how long to wait in the Retry-After header.
Hosted providers also answer 500/502/503/504 for a short time when they are
busy; one failed call must not fail a whole evaluation run.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import ClassVar

import httpx

from ..config import ProviderConfig


class RetryWaits:
    """Seconds that the retries of the current request slept.

    The wait is not time with the model, so the gateway takes it out of the
    upstream time that it reports (X-Upstream-Seconds).
    """

    _current: ClassVar[ContextVar[RetryWaits | None]] = ContextVar(
        "retry_waits", default=None
    )

    def __init__(self) -> None:
        self.seconds = 0.0

    @classmethod
    def start(cls) -> RetryWaits:
        """A new count for the request that runs in this context."""
        waits = cls()
        cls._current.set(waits)
        return waits

    @classmethod
    def add(cls, seconds: float) -> None:
        if (waits := cls._current.get()) is not None:
            waits.seconds += seconds


class RateLimitRetry:
    """Sends a request again after a 429 or 5xx, at most ``max_retries`` times.

    The wait is the provider's Retry-After value, or an exponential backoff
    when the header is missing. A wait longer than ``max_retry_wait_s``
    stops the retries: the caller gets the last error response.
    """

    STATUSES = frozenset({429, 500, 502, 503, 504})
    HEADER = "retry-after"
    FIRST_BACKOFF_S = 1.0

    def __init__(
        self,
        config: ProviderConfig,
        sleep: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self.max_retries = config.max_retries
        self.max_wait_s = config.max_retry_wait_s
        self._sleep = sleep or asyncio.sleep

    async def send(
        self, request: Callable[[], Awaitable[httpx.Response]]
    ) -> httpx.Response:
        """Return the first response that is not a retry status, or the last one."""
        response = await request()
        for attempt in range(self.max_retries):
            if response.status_code not in self.STATUSES:
                return response
            wait_s = self.wait_s(response, attempt)
            if wait_s > self.max_wait_s:
                return response
            await response.aclose()
            await self._sleep(wait_s)
            RetryWaits.add(wait_s)
            response = await request()
        return response

    def wait_s(self, response: httpx.Response, attempt: int) -> float:
        """Seconds to wait before the next attempt."""
        header = response.headers.get(self.HEADER, "")
        try:
            return max(float(header), 0.0)
        except ValueError:
            return self.FIRST_BACKOFF_S * 2**attempt
