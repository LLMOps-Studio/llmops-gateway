from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

from .base import ChatResult, Provider, StreamEvent, text_of


def _options(req: dict[str, Any]) -> dict[str, Any]:
    opts: dict[str, Any] = {}
    for src, dst in (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("seed", "seed"),
    ):
        if req.get(src) is not None:
            opts[dst] = req[src]
    if req.get("max_tokens") is not None:
        opts["num_predict"] = req["max_tokens"]
    if req.get("stop"):
        opts["stop"] = req["stop"] if isinstance(req["stop"], list) else [req["stop"]]
    return opts


class OllamaProvider(Provider):
    def _body(self, model: str, req: dict[str, Any], stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": m.get("role", "user"), "content": text_of(m.get("content"))}
                for m in req.get("messages", [])
            ],
            "stream": stream,
            "options": _options(req),
        }
        fmt = (req.get("response_format") or {}).get("type")
        if fmt == "json_object":
            body["format"] = "json"
        return body

    async def chat(self, model: str, req: dict[str, Any]) -> ChatResult:
        resp = await self.client.post(
            f"{self.cfg.base_url}/api/chat", json=self._body(model, req, False)
        )
        self.raise_for(resp)
        data = resp.json()
        return ChatResult(
            content=data.get("message", {}).get("content", ""),
            prompt_tokens=data.get("prompt_eval_count", 0) or 0,
            completion_tokens=data.get("eval_count", 0) or 0,
            finish_reason="length" if data.get("done_reason") == "length" else "stop",
        )

    async def stream(
        self, model: str, req: dict[str, Any]
    ) -> AsyncIterator[StreamEvent]:
        async with self.client.stream(
            "POST", f"{self.cfg.base_url}/api/chat", json=self._body(model, req, True)
        ) as resp:
            if resp.status_code >= 400:
                await resp.aread()
                self.raise_for(resp)
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                chunk = json.loads(line)
                text = chunk.get("message", {}).get("content", "")
                if text:
                    yield StreamEvent(delta=text)
                if chunk.get("done"):
                    yield StreamEvent(
                        prompt_tokens=chunk.get("prompt_eval_count", 0) or 0,
                        completion_tokens=chunk.get("eval_count", 0) or 0,
                        finish_reason=(
                            "length" if chunk.get("done_reason") == "length" else "stop"
                        ),
                    )

    async def list_models(self) -> list[str]:
        resp = await self.client.get(f"{self.cfg.base_url}/api/tags", timeout=10)
        self.raise_for(resp)
        return [m["name"] for m in resp.json().get("models", [])]
