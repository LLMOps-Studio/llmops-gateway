"""Anthropic Messages API. Streaming is served as one chunk (base class)."""

from __future__ import annotations

from typing import Any

from .base import ChatResult, Provider, text_of

API_VERSION = "2023-06-01"
_FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}


class AnthropicProvider(Provider):
    default_max_tokens = 1024

    def _body(self, model: str, req: dict[str, Any]) -> dict[str, Any]:
        system = [
            text_of(m.get("content"))
            for m in req.get("messages", [])
            if m.get("role") == "system"
        ]
        messages = [
            {"role": m["role"], "content": text_of(m.get("content"))}
            for m in req.get("messages", [])
            if m.get("role") in ("user", "assistant")
        ]
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": req.get("max_tokens") or self.default_max_tokens,
        }
        if system:
            body["system"] = "\n\n".join(system)
        for k in ("temperature", "top_p"):
            if req.get(k) is not None:
                body[k] = req[k]
        if stop := req.get("stop"):
            body["stop_sequences"] = stop if isinstance(stop, list) else [stop]
        return body

    async def chat(self, model: str, req: dict[str, Any]) -> ChatResult:
        resp = await self.client.post(
            f"{self.cfg.base_url}/v1/messages",
            json=self._body(model, req),
            headers={
                "x-api-key": self.cfg.api_key,
                "anthropic-version": API_VERSION,
            },
        )
        self.raise_for(resp)
        data = resp.json()
        text = "".join(
            b.get("text", "")
            for b in data.get("content", [])
            if b.get("type") == "text"
        )
        usage = data.get("usage") or {}
        return ChatResult(
            content=text,
            prompt_tokens=usage.get("input_tokens", 0) or 0,
            completion_tokens=usage.get("output_tokens", 0) or 0,
            finish_reason=_FINISH.get(data.get("stop_reason") or "", "stop"),
        )
