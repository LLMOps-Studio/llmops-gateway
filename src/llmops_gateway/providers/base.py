"""Provider adapter contract.

The gateway speaks the OpenAI chat format internally. Each adapter maps a
chat request to its upstream API and returns text plus the token usage that
the upstream reports.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx

from ..config import ProviderConfig


@dataclass
class ChatResult:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"


@dataclass
class StreamEvent:
    """A text delta, or (at the end) the usage of the whole response."""

    delta: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None


class UpstreamError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def text_of(content: Any) -> str:
    """Return the text of an OpenAI message content (string or parts list)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            p.get("text", "")
            for p in content
            if isinstance(p, dict) and p.get("type") == "text"
        )
    return ""


class Provider:
    def __init__(self, name: str, cfg: ProviderConfig, client: httpx.AsyncClient):
        self.name = name
        self.cfg = cfg
        self.client = client

    async def chat(self, model: str, req: dict[str, Any]) -> ChatResult:
        raise NotImplementedError

    async def stream(
        self, model: str, req: dict[str, Any]
    ) -> AsyncIterator[StreamEvent]:
        # Default: one chunk from the non-streaming call.
        result = await self.chat(model, req)
        yield StreamEvent(delta=result.content)
        yield StreamEvent(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            finish_reason=result.finish_reason,
        )

    async def list_models(self) -> list[str]:
        return []

    @staticmethod
    def raise_for(resp: httpx.Response) -> None:
        if resp.status_code >= 400:
            raise UpstreamError(resp.status_code, resp.text[:500])
