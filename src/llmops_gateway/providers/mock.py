"""Mock provider for CI and load tests: no GPU, no network, no cost.

Latency follows a log-normal distribution fitted to the configured p50 and
p95 (milliseconds). The answer is deterministic for a given prompt, so
tests can assert on it. ``MOCK_SEED`` fixes the latency sequence.
"""

from __future__ import annotations

import asyncio
import math
import os
import random
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import ProviderConfig
from ..limits import TokenEstimator
from ..models import ChatMessages, ChatResult, StreamEvent
from .base import Provider


class MockProvider(Provider):
    Z_95 = 1.6448536269514722  # standard normal quantile of 0.95
    MODEL_NAME = "mock"
    ANSWER_PREFIX = "mock answer: "
    # Share of the latency before the first streamed token.
    FIRST_TOKEN_SHARE = 1 / 3

    def __init__(
        self,
        name: str,
        config: ProviderConfig,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(name, config, client)
        seed = os.getenv("MOCK_SEED")
        self._random = random.Random(int(seed)) if seed else random.Random()

    async def chat(self, model: str, request: dict[str, Any]) -> ChatResult:
        await asyncio.sleep(self.sample_latency_s())
        prompt, answer = self._answer(request)
        return ChatResult(
            content=answer,
            prompt_tokens=TokenEstimator.estimate(prompt),
            completion_tokens=TokenEstimator.estimate(answer),
        )

    async def stream(
        self, model: str, request: dict[str, Any]
    ) -> AsyncIterator[StreamEvent]:
        total = self.sample_latency_s()
        prompt, answer = self._answer(request)
        words = answer.split(" ")
        await asyncio.sleep(total * self.FIRST_TOKEN_SHARE)
        word_delay = total * (1 - self.FIRST_TOKEN_SHARE) / max(len(words), 1)
        for index, word in enumerate(words):
            yield StreamEvent(delta=word if index == 0 else " " + word)
            await asyncio.sleep(word_delay)
        yield StreamEvent(
            prompt_tokens=TokenEstimator.estimate(prompt),
            completion_tokens=TokenEstimator.estimate(answer),
            finish_reason="stop",
        )

    async def list_models(self) -> list[str]:
        return [self.MODEL_NAME]

    def sample_latency_s(self) -> float:
        p50 = max(self.config.latency_ms.p50, 0.0)
        p95 = max(self.config.latency_ms.p95, p50)
        if p50 <= 0:
            return 0.0
        sigma = (math.log(p95) - math.log(p50)) / self.Z_95 if p95 > p50 else 0.0
        return self._random.lognormvariate(math.log(p50), sigma) / 1000.0

    def _answer(self, request: dict[str, Any]) -> tuple[str, str]:
        messages = request.get("messages", [])
        prompt = ChatMessages.join_text(messages)
        user_messages = [m for m in messages if m.get("role") == "user"]
        last = (
            ChatMessages.text_of(user_messages[-1].get("content"))
            if user_messages
            else ""
        )
        return prompt, f"{self.ANSWER_PREFIX}{last[:200]}"
