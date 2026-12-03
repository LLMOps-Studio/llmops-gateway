from __future__ import annotations

import httpx

from ..config import ProviderConfig
from .anthropic import AnthropicProvider
from .base import ChatResult, Provider, StreamEvent, UpstreamError
from .mock import MockProvider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider

_KINDS: dict[str, type[Provider]] = {
    "ollama": OllamaProvider,
    "openai_compat": OpenAICompatProvider,
    "anthropic": AnthropicProvider,
    "mock": MockProvider,
}


def build_provider(
    name: str, cfg: ProviderConfig, client: httpx.AsyncClient
) -> Provider:
    return _KINDS[cfg.kind](name, cfg, client)


__all__ = [
    "ChatResult",
    "Provider",
    "StreamEvent",
    "UpstreamError",
    "build_provider",
]
