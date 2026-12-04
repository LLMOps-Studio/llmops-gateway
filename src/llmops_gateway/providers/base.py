"""Provider adapter contract.

The gateway speaks the OpenAI chat format internally. Each adapter maps a
chat request to its upstream API and returns text plus the token usage that
the upstream reports.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..config import ProviderConfig
from ..errors import UpstreamError
from ..models import ChatResult, StreamEvent


class Provider(ABC):
    def __init__(
        self, name: str, config: ProviderConfig, client: httpx.AsyncClient
    ) -> None:
        self.name = name
        self.config = config
        self.client = client

    @property
    def is_ollama(self) -> bool:
        return self.config.kind == "ollama"

    @abstractmethod
    async def chat(self, model: str, request: dict[str, Any]) -> ChatResult:
        """Return the complete answer for an OpenAI-format chat request."""

    async def stream(
        self, model: str, request: dict[str, Any]
    ) -> AsyncIterator[StreamEvent]:
        """Stream the answer. The default sends the complete answer as one delta."""
        result = await self.chat(model, request)
        yield StreamEvent(delta=result.content)
        yield StreamEvent(
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            finish_reason=result.finish_reason,
        )

    async def list_models(self) -> list[str]:
        return []

    @staticmethod
    def raise_for(response: httpx.Response) -> None:
        if response.status_code >= 400:
            raise UpstreamError(response.status_code, response.text[:500])
