"""Admin endpoints: providers, keys, models, egress and Ollama. Admin keys only.

Each change applies to the next request and stays over a restart. The value
of a provider key goes in only: no answer has it.
"""

from __future__ import annotations

from fastapi import APIRouter, Path, Request

from ..models import (
    EgressChange,
    ModelAdd,
    OllamaChange,
    OllamaReport,
    ProviderAdd,
    ProviderKeyChange,
    ProviderReport,
    UpstreamModels,
)
from ..service import GatewayService


class AdminRoutes:
    NAME = r"^[a-z0-9][a-z0-9-]{0,62}$"
    ALIAS = r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,199}$"

    def __init__(self, service: GatewayService) -> None:
        self.service = service
        self.router = APIRouter(prefix="/admin", tags=["admin"])
        routes = [
            ("/providers", self.providers, "GET", ProviderReport),
            ("/egress", self.set_egress, "PUT", ProviderReport),
            ("/providers/{name}", self.add_provider, "PUT", ProviderReport),
            ("/providers/{name}", self.remove_provider, "DELETE", ProviderReport),
            ("/providers/{name}/key", self.set_key, "PUT", ProviderReport),
            ("/providers/{name}/key", self.remove_key, "DELETE", ProviderReport),
            ("/providers/{name}/models", self.upstream_models, "GET", UpstreamModels),
            ("/models/{alias:path}", self.add_model, "PUT", ProviderReport),
            ("/models/{alias:path}", self.remove_model, "DELETE", ProviderReport),
            ("/ollama", self.ollama, "GET", OllamaReport),
            ("/ollama", self.set_ollama, "PUT", OllamaReport),
        ]
        for path, endpoint, method, model in routes:
            self.router.add_api_route(
                path, endpoint, methods=[method], response_model=model
            )

    def _admin(self, request: Request) -> None:
        self.service.require_admin(self.service.authenticate(request))

    def _changed(self) -> ProviderReport:
        self.service.sync_providers()
        return self.service.provider_report()

    async def providers(self, request: Request) -> ProviderReport:
        """Providers with key status (never the key), models and egress state."""
        self._admin(request)
        return self.service.provider_report()

    async def set_egress(self, body: EgressChange, request: Request) -> ProviderReport:
        """Change the egress mode, the allowlist of remote hosts, or both. In
        local-only mode no remote provider is reachable."""
        self._admin(request)
        self.service.settings.set_egress(body.mode, body.allowlist)
        return self._changed()

    async def set_key(
        self, name: str, body: ProviderKeyChange, request: Request
    ) -> ProviderReport:
        self._admin(request)
        self.service.settings.set_key(name, body.key.get_secret_value())
        return self._changed()

    async def remove_key(self, name: str, request: Request) -> ProviderReport:
        """Forget the key of the app; a key of the environment is used again."""
        self._admin(request)
        self.service.settings.set_key(name, None)
        return self._changed()

    async def add_provider(
        self, body: ProviderAdd, request: Request, name: str = Path(pattern=NAME)
    ) -> ProviderReport:
        """Add an OpenAI-compatible server, for example vLLM or LM Studio."""
        self._admin(request)
        self.service.settings.add_provider(name, body.base_url)
        return self._changed()

    async def remove_provider(self, name: str, request: Request) -> ProviderReport:
        self._admin(request)
        self.service.settings.remove_provider(name)
        return self._changed()

    async def upstream_models(self, name: str, request: Request) -> UpstreamModels:
        """The models that a provider offers; a test of its key too."""
        self._admin(request)
        return await self.service.upstream_models(name)

    async def add_model(
        self, body: ModelAdd, request: Request, alias: str = Path(pattern=ALIAS)
    ) -> ProviderReport:
        """Give a model of a provider a name that agents can use."""
        self._admin(request)
        self.service.settings.add_model(alias, body.provider, body.model)
        return self._changed()

    async def remove_model(self, alias: str, request: Request) -> ProviderReport:
        self._admin(request)
        self.service.settings.remove_model(alias)
        return self._changed()

    async def ollama(self, request: Request) -> OllamaReport:
        """The Ollama in use, and the ones found on this computer."""
        self._admin(request)
        return await self.service.ollama_report()

    async def set_ollama(self, body: OllamaChange, request: Request) -> OllamaReport:
        self._admin(request)
        return await self.service.set_ollama(body.url)
