"""Any OpenAI-compatible upstream: vLLM, Groq, OpenRouter, OpenAI, LM Studio."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from .base import ChatResult, Provider, StreamEvent

# Request fields that are forwarded unchanged.
_PASS = (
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


class OpenAICompatProvider(Provider):
    def _headers(self) -> dict[str, str]:
        key = self.cfg.api_key
        return {"Authorization": f"Bearer {key}"} if key else {}

    def _body(self, model: str, req: dict[str, Any], stream: bool) -> dict[str, Any]:
        body = {k: req[k] for k in _PASS if k in req}
        body["model"] = model
        body["stream"] = stream
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    async def chat(self, model: str, req: dict[str, Any]) -> ChatResult:
        resp = await self.client.post(
            f"{self.cfg.base_url}/chat/completions",
            json=self._body(model, req, False),
            headers=self._headers(),
        )
        self.raise_for(resp)
        data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        usage = data.get("usage") or {}
        return ChatResult(
            content=(choice.get("message") or {}).get("content") or "",
            prompt_tokens=usage.get("prompt_tokens", 0) or 0,
            completion_tokens=usage.get("completion_tokens", 0) or 0,
            finish_reason=choice.get("finish_reason") or "stop",
        )

    async def stream(
        self, model: str, req: dict[str, Any]
    ) -> AsyncIterator[StreamEvent]:
        finish: str | None = None
        async with self.client.stream(
            "POST",
            f"{self.cfg.base_url}/chat/completions",
            json=self._body(model, req, True),
            headers=self._headers(),
        ) as resp:
            if resp.status_code >= 400:
                await resp.aread()
                self.raise_for(resp)
            async for line in resp.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                for choice in chunk.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content") or ""
                    if text:
                        yield StreamEvent(delta=text)
                    finish = choice.get("finish_reason") or finish
                if usage := chunk.get("usage"):
                    yield StreamEvent(
                        prompt_tokens=usage.get("prompt_tokens", 0) or 0,
                        completion_tokens=usage.get("completion_tokens", 0) or 0,
                        finish_reason=finish or "stop",
                    )

    async def list_models(self) -> list[str]:
        resp = await self.client.get(
            f"{self.cfg.base_url}/models", headers=self._headers(), timeout=10
        )
        self.raise_for(resp)
        return [m["id"] for m in resp.json().get("data", [])]
