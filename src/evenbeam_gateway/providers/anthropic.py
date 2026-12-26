"""Anthropic Messages API. Streaming is served as one delta (base class)."""

from __future__ import annotations

from typing import Any

from ..models import ChatMessages, ChatResult
from .base import Provider


class AnthropicProvider(Provider):
    API_VERSION = "2023-06-01"
    DEFAULT_MAX_TOKENS = 1024
    FINISH_REASONS = {
        "end_turn": "stop",
        "stop_sequence": "stop",
        "max_tokens": "length",
    }

    async def chat(self, model: str, request: dict[str, Any]) -> ChatResult:
        response = await self.client.post(
            f"{self.config.base_url}/v1/messages",
            json=self._body(model, request),
            headers=self._headers(),
        )
        self.raise_for(response)
        data = response.json()
        text = "".join(
            block.get("text", "")
            for block in data.get("content", [])
            if block.get("type") == "text"
        )
        usage = data.get("usage") or {}
        return ChatResult(
            content=text,
            prompt_tokens=usage.get("input_tokens", 0) or 0,
            completion_tokens=usage.get("output_tokens", 0) or 0,
            finish_reason=self.FINISH_REASONS.get(
                data.get("stop_reason") or "", "stop"
            ),
        )

    async def list_models(self) -> list[str]:
        response = await self.client.get(
            f"{self.config.base_url}/v1/models", headers=self._headers(), timeout=10
        )
        self.raise_for(response)
        return [model["id"] for model in response.json().get("data", [])]

    def _headers(self) -> dict[str, str]:
        return {
            "x-api-key": self.config.api_key,
            "anthropic-version": self.API_VERSION,
        }

    def _body(self, model: str, request: dict[str, Any]) -> dict[str, Any]:
        messages = ChatMessages.normalize(request.get("messages", []))
        system = [m["content"] for m in messages if m["role"] == "system"]
        body: dict[str, Any] = {
            "model": model,
            "messages": [m for m in messages if m["role"] in ("user", "assistant")],
            "max_tokens": request.get("max_tokens") or self.DEFAULT_MAX_TOKENS,
        }
        if system:
            body["system"] = "\n\n".join(system)
        for name in ("temperature", "top_p"):
            if request.get(name) is not None:
                body[name] = request[name]
        if stop := request.get("stop"):
            body["stop_sequences"] = stop if isinstance(stop, list) else [stop]
        return body
