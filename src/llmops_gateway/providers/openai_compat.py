"""Any OpenAI-compatible upstream: vLLM, Groq, OpenRouter, OpenAI, LM Studio."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from functools import partial
from typing import Any

from ..models import ChatResult, StreamEvent
from .base import Provider
from .retry import RateLimitRetry


class OpenAICompatProvider(Provider):
    # Request fields that are forwarded unchanged.
    FORWARDED_FIELDS = (
        "messages",
        "temperature",
        "top_p",
        "max_tokens",
        "stop",
        "seed",
        "response_format",
        "tools",
        "tool_choice",
        "presence_penalty",
        "frequency_penalty",
    )
    SSE_DATA = "data:"
    SSE_DONE = "[DONE]"

    async def chat(self, model: str, request: dict[str, Any]) -> ChatResult:
        response = await RateLimitRetry(self.config).send(
            partial(
                self.client.post,
                f"{self.config.base_url}/chat/completions",
                json=self._body(model, request, stream=False),
                headers=self._headers(),
            )
        )
        self.raise_for(response)
        data = response.json()
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        return ChatResult(
            content=(choice.get("message") or {}).get("content") or "",
            prompt_tokens=usage.get("prompt_tokens", 0) or 0,
            completion_tokens=usage.get("completion_tokens", 0) or 0,
            finish_reason=choice.get("finish_reason") or "stop",
        )

    async def stream(
        self, model: str, request: dict[str, Any]
    ) -> AsyncIterator[StreamEvent]:
        finish_reason: str | None = None
        upstream = self.client.build_request(
            "POST",
            f"{self.config.base_url}/chat/completions",
            json=self._body(model, request, stream=True),
            headers=self._headers(),
        )
        response = await RateLimitRetry(self.config).send(
            partial(self.client.send, upstream, stream=True)
        )
        try:
            if response.status_code >= 400:
                await response.aread()
                self.raise_for(response)
            async for line in response.aiter_lines():
                if not line.startswith(self.SSE_DATA):
                    continue
                payload = line[len(self.SSE_DATA) :].strip()
                if payload == self.SSE_DONE:
                    break
                chunk = json.loads(payload)
                for choice in chunk.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content") or ""
                    if text:
                        yield StreamEvent(delta=text)
                    finish_reason = choice.get("finish_reason") or finish_reason
                if usage := chunk.get("usage"):
                    yield StreamEvent(
                        prompt_tokens=usage.get("prompt_tokens", 0) or 0,
                        completion_tokens=usage.get("completion_tokens", 0) or 0,
                        finish_reason=finish_reason or "stop",
                    )
        finally:
            await response.aclose()

    async def list_models(self) -> list[str]:
        response = await self.client.get(
            f"{self.config.base_url}/models", headers=self._headers(), timeout=10
        )
        self.raise_for(response)
        return [model["id"] for model in response.json().get("data", [])]

    def _headers(self) -> dict[str, str]:
        api_key = self.config.api_key
        return {"Authorization": f"Bearer {api_key}"} if api_key else {}

    def _body(
        self, model: str, request: dict[str, Any], stream: bool
    ) -> dict[str, Any]:
        body = {
            name: request[name] for name in self.FORWARDED_FIELDS if name in request
        }
        body["model"] = model
        body["stream"] = stream
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body
