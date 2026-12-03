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

from ..limits import estimate_tokens
from .base import ChatResult, Provider, StreamEvent, text_of

_Z95 = 1.6448536269514722


class MockProvider(Provider):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        seed = os.getenv("MOCK_SEED")
        self._rng = random.Random(int(seed)) if seed else random.Random()

    def sample_latency_s(self) -> float:
        p50 = max(self.cfg.latency_ms.p50, 0.0)
        p95 = max(self.cfg.latency_ms.p95, p50)
        if p50 <= 0:
            return 0.0
        sigma = (math.log(p95) - math.log(p50)) / _Z95 if p95 > p50 else 0.0
        return self._rng.lognormvariate(math.log(p50), sigma) / 1000.0

    @staticmethod
    def _answer(req: dict[str, Any]) -> tuple[str, str]:
        prompt = "\n".join(text_of(m.get("content")) for m in req.get("messages", []))
        users = [m for m in req.get("messages", []) if m.get("role") == "user"]
        last = text_of(users[-1].get("content")) if users else ""
        return prompt, f"mock answer: {last[:200]}"

    async def chat(self, model: str, req: dict[str, Any]) -> ChatResult:
        await asyncio.sleep(self.sample_latency_s())
        prompt, answer = self._answer(req)
        return ChatResult(
            content=answer,
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(answer),
        )

    async def stream(
        self, model: str, req: dict[str, Any]
    ) -> AsyncIterator[StreamEvent]:
        total = self.sample_latency_s()
        prompt, answer = self._answer(req)
        words = answer.split(" ")
        # About a third of the time before the first token, the rest spread out.
        await asyncio.sleep(total / 3)
        for i, word in enumerate(words):
            yield StreamEvent(delta=word if i == 0 else " " + word)
            await asyncio.sleep((2 * total / 3) / max(len(words), 1))
        yield StreamEvent(
            prompt_tokens=estimate_tokens(prompt),
            completion_tokens=estimate_tokens(answer),
            finish_reason="stop",
        )

    async def list_models(self) -> list[str]:
        return ["mock"]
