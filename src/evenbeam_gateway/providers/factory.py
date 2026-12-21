from __future__ import annotations

import httpx

from ..config import ProviderConfig
from .anthropic import AnthropicProvider
from .base import Provider
from .mock import MockProvider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider


class ProviderFactory:
    KINDS: dict[str, type[Provider]] = {
        "ollama": OllamaProvider,
        "openai_compat": OpenAICompatProvider,
        "anthropic": AnthropicProvider,
        "mock": MockProvider,
    }

    @classmethod
    def build(
        cls, name: str, config: ProviderConfig, client: httpx.AsyncClient
    ) -> Provider:
        return cls.KINDS[config.kind](name, config, client)
