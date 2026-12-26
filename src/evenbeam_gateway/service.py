"""Core gateway logic: admission, upstream calls and accounting.

The route classes translate wire formats. ``GatewayService`` decides
whether a request may run, calls the provider, and records metrics, token
usage and one log line for each request.

Admission checks, in this order: API key, model name, model allowlist of the
key, egress policy, input size, rate limit, daily token budget, and last a
concurrency slot of the provider (it may wait for one).
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import time
from collections.abc import AsyncIterator
from typing import Any, NoReturn
from urllib.parse import urlparse

import httpx
from fastapi import Request

from .concurrency import MemorySlots, ProviderSlots, SlotLease
from .config import GatewayConfig
from .egress import EgressPolicy
from .errors import GatewayError, UpstreamError
from .keys import KeyStore
from .limits import RateLimiter, TokenEstimator
from .metrics import GatewayMetrics
from .models import (
    ApiKey,
    ChatResult,
    ModelStatus,
    OllamaReport,
    OllamaServer,
    ProviderReport,
    ProviderStatus,
    RequestContext,
    StreamEvent,
    UpstreamModels,
)
from .pacing import MemoryPacer, ProviderPacer
from .providers import OllamaProvider, Provider, ProviderFactory
from .providers.retry import RetryWaits
from .settings import LiveSettings
from .state import StateFile
from .vault import KeyVault

logger = logging.getLogger(__name__)


class GatewayService:
    UPSTREAM_ERRORS = (UpstreamError, httpx.HTTPError)
    BEARER_PREFIX = "bearer "
    PROBE_TIMEOUT_S = 2.0

    def __init__(
        self,
        config: GatewayConfig,
        keys: KeyStore,
        limiter: RateLimiter,
        metrics: GatewayMetrics,
        transport: httpx.AsyncBaseTransport | None = None,
        slots: ProviderSlots | None = None,
        pacer: ProviderPacer | None = None,
    ) -> None:
        self.config = config
        self.keys = keys
        self.limiter = limiter
        self.slots = slots or MemorySlots()
        self.pacer = pacer or MemoryPacer()
        self.metrics = metrics
        self.settings = LiveSettings(
            config, StateFile(config.state_file), KeyVault(config.secret_path)
        )
        self.providers: dict[str, Provider] = {}
        self._transport = transport
        self._started = False

    # ------------------------------------------------------------- lifecycle

    async def start(self) -> None:
        self._started = True
        self.sync_providers()
        if self.config.require_auth and len(self.keys) == 0:
            logger.warning(
                "Authentication is on but no API keys are loaded (keys file: %r). "
                "Every LLM request will get HTTP 401.",
                self.config.keys_file,
            )

    async def stop(self) -> None:
        self._started = False
        for provider in self.providers.values():
            await provider.client.aclose()
        self.providers.clear()

    def sync_providers(self) -> None:
        """Makes an adapter for each provider of the settings.

        The adapter of a removed server stays for its running requests; no
        new request can reach it.
        """
        if not self._started:
            return
        for name, provider_config in self.config.providers.items():
            known = self.providers.get(name)
            if known is not None and known.config is provider_config:
                continue
            client = httpx.AsyncClient(
                timeout=provider_config.timeout_s, transport=self._transport
            )
            self.providers[name] = ProviderFactory.build(name, provider_config, client)

    def refresh(self) -> None:
        """Takes over a change that another replica wrote."""
        if self.settings.reload():
            self.sync_providers()

    @property
    def egress(self) -> EgressPolicy:
        return EgressPolicy(self.config.egress)

    # ------------------------------------------------------------- access

    def authenticate(self, request: Request) -> ApiKey:
        self.refresh()
        key = self.keys.lookup(self._raw_key(request))
        if key is not None:
            return key
        if not self.config.require_auth:
            return ApiKey.anonymous()
        self.metrics.record_rejection("none", "invalid_api_key")
        raise GatewayError(401, "invalid_api_key", "Missing or invalid API key.")

    def reject(
        self,
        key: ApiKey,
        status: int,
        code: str,
        message: str,
        headers: dict[str, str] | None = None,
    ) -> NoReturn:
        self.metrics.record_rejection(key.label, code)
        raise GatewayError(status, code, message, headers)

    def provider_report(self) -> ProviderReport:
        """Each provider with its key status and whether egress allows it."""
        statuses = []
        for name, provider in sorted(self.config.providers.items()):
            statuses.append(
                ProviderStatus(
                    name=name,
                    kind=provider.kind,
                    local=provider.local,
                    host=urlparse(provider.base_url).hostname or "",
                    key_env=provider.api_key_env,
                    key_set=bool(provider.api_key),
                    key_source=self.settings.key_source(name),
                    allowed=self.egress.allows(provider),
                    added=provider.added,
                )
            )
        return ProviderReport(
            egress_mode=self.egress.mode,
            egress_locked=self.config.egress_locked,
            allowlist=list(self.config.egress.allowlist),
            providers=statuses,
            models=[
                ModelStatus(
                    name=alias,
                    provider=spec.provider,
                    model=spec.model or alias,
                    added=alias in self.settings.state.models,
                )
                for alias, spec in sorted(self.config.models.items())
            ],
        )

    async def upstream_models(self, name: str) -> UpstreamModels:
        """The models that a provider offers with the key that it has."""
        provider = self.settings.provider(name)
        if not self.egress.allows(provider):
            raise GatewayError(
                403, "egress_blocked", f"The traffic to '{name}' is blocked."
            )
        try:
            models = await self.providers[name].list_models()
        except self.UPSTREAM_ERRORS as exc:
            raise self._unreachable(name, exc) from exc
        return UpstreamModels(provider=name, models=sorted(models))

    @staticmethod
    def _unreachable(name: str, exc: Exception) -> GatewayError:
        if isinstance(exc, UpstreamError) and exc.status in (401, 403):
            return GatewayError(
                502, "key_refused", f"Provider '{name}' refused the key."
            )
        detail = str(exc.status) if isinstance(exc, UpstreamError) else "no answer"
        return GatewayError(
            502, "upstream_unreachable", f"Provider '{name}': {detail}."
        )

    # ------------------------------------------------------------- Ollama

    async def ollama_report(self) -> OllamaReport:
        """The Ollama in use, and the servers found on this computer."""
        name = self.settings.ollama_name()
        if name is None:
            raise GatewayError(404, "no_ollama", "No Ollama provider is configured.")
        url = self.config.providers[name].base_url
        servers = await asyncio.gather(
            *(self.find_ollama(item) for item in self.settings.ollama_candidates())
        )
        found = [server for server in servers if server is not None]
        return OllamaReport(
            url=url,
            connected=any(server.url == url for server in found),
            changed=self.settings.state.ollama_url is not None,
            found=found,
        )

    async def find_ollama(self, url: str) -> OllamaServer | None:
        """The server at ``url``, or None when no Ollama answers there."""
        try:
            async with httpx.AsyncClient(
                timeout=self.PROBE_TIMEOUT_S, transport=self._transport
            ) as client:
                response = await client.get(f"{url}/api/tags")
            models = response.json()["models"] if response.is_success else None
            if models is None:
                return None
            names = sorted(str(model["name"]) for model in models)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return None
        return OllamaServer(
            url=url, models=names, this_computer=self.settings.on_this_computer(url)
        )

    async def set_ollama(self, url: str | None) -> OllamaReport:
        """Uses the Ollama at ``url`` for the next request, if it answers."""
        if url is not None:
            url = self.settings.clean_url(url)
            if await self.find_ollama(url) is None:
                raise GatewayError(
                    502, "ollama_unreachable", f"No Ollama answers at {url}."
                )
        self.settings.set_ollama(url)
        return await self.ollama_report()

    def require_admin(self, key: ApiKey) -> None:
        if not key.admin:
            self.reject(key, 403, "admin_required", "Only admin keys may do this.")

    def require_model(self, key: ApiKey, model: str) -> None:
        if not key.allows_model(model):
            self.reject(key, 403, "model_not_allowed", f"Key may not use '{model}'.")

    def is_visible(self, key: ApiKey, model: str, provider_name: str) -> bool:
        """True when the key may use the model and egress permits its provider."""
        provider = self.config.providers[provider_name]
        return key.allows_model(model) and self.egress.allows(provider)

    async def model_owners(self) -> dict[str, str]:
        """Model name -> provider name, for aliases and default provider models."""
        owners = {alias: spec.provider for alias, spec in self.config.models.items()}
        default = self.config.default_provider
        if default:
            try:
                for name in await self.providers[default].list_models():
                    owners.setdefault(name, default)
            except self.UPSTREAM_ERRORS:
                logger.warning("Cannot list the models of provider %r.", default)
        return owners

    def ollama_provider(self) -> OllamaProvider:
        """The Ollama provider for raw Ollama API calls (default one first)."""
        names = [self.config.default_provider, *self.config.providers]
        for name in names:
            provider = self.providers.get(name)
            if isinstance(provider, OllamaProvider):
                return provider
        raise GatewayError(404, "no_ollama", "No Ollama provider is configured.")

    # ------------------------------------------------------------- admission

    async def admit(
        self,
        request: Request,
        model: str,
        input_text: str,
        max_tokens: int | None,
    ) -> RequestContext:
        started_at = time.perf_counter()
        key = self.authenticate(request)
        if not model:
            self.reject(key, 400, "model_required", "The request has no model.")
        try:
            route = self.config.resolve(model)
        except KeyError:
            self.reject(key, 404, "model_not_found", f"Unknown model '{model}'.")
        self.require_model(key, model)
        if not self.egress.allows(route.provider):
            self.reject(
                key,
                403,
                "egress_blocked",
                f"Provider '{route.provider_name}' is outside the deployment and "
                f"egress mode is '{self.egress.mode}'.",
            )
        self._check_input_size(key, input_text)
        await self._check_rate(key)
        await self._check_budget(key)
        context = RequestContext(
            key=key,
            alias=route.alias,
            provider=self.providers[route.provider_name],
            upstream_model=route.upstream_model,
            max_tokens=self._cap_output(max_tokens),
            started_at=started_at,
        )
        context.paced_s = await self._wait_turn(key, route.provider_name)
        context.slot = await self._take_slot(key, route.provider_name)
        return context

    async def _wait_turn(self, key: ApiKey, provider_name: str) -> float:
        """Wait for the provider's next start time when it has an rpm limit."""
        provider = self.config.providers[provider_name]
        if provider.rpm is None:
            return 0.0
        waited = await self.pacer.wait_turn(
            provider_name, provider.rpm, provider.queue_timeout_s
        )
        if waited is None:
            self.reject(
                key,
                429,
                "provider_rate_limit",
                f"Provider '{provider_name}' takes {provider.rpm} requests per "
                f"minute; no start time was free in "
                f"{provider.queue_timeout_s:g} s.",
                headers={
                    "Retry-After": str(max(1, math.ceil(provider.queue_timeout_s)))
                },
            )
        return waited

    async def _take_slot(self, key: ApiKey, provider_name: str) -> SlotLease | None:
        provider = self.config.providers[provider_name]
        if provider.max_concurrency is None:
            return None
        lease = await self.slots.acquire(
            provider_name,
            provider.max_concurrency,
            provider.queue_timeout_s,
            provider.lease_s,
        )
        if lease is None:
            self.reject(
                key,
                429,
                "provider_busy",
                f"Provider '{provider_name}' has {provider.max_concurrency} "
                f"requests in flight; no slot was free in "
                f"{provider.queue_timeout_s:g} s.",
                headers={
                    "Retry-After": str(max(1, math.ceil(provider.queue_timeout_s)))
                },
            )
        self.metrics.record_slot_taken(provider_name, lease.waited_s)
        return lease

    def _check_input_size(self, key: ApiKey, input_text: str) -> None:
        limit = self.config.limits.max_input_tokens
        if TokenEstimator.estimate(input_text) > limit:
            self.reject(
                key, 413, "input_too_large", f"Input exceeds {limit} tokens (approx.)."
            )

    async def _check_rate(self, key: ApiKey) -> None:
        rpm = key.rpm or self.config.limits.default_rpm
        if not await self.limiter.hit(key.name, rpm):
            self.reject(
                key,
                429,
                "rate_limited",
                f"More than {rpm} requests per minute.",
                headers={"Retry-After": str(int(RateLimiter.WINDOW_S))},
            )

    async def _check_budget(self, key: ApiKey) -> None:
        budget = key.daily_tokens or self.config.limits.default_daily_tokens
        if await self.limiter.tokens_used(key.name) >= budget:
            self.reject(
                key,
                429,
                "token_budget_exceeded",
                f"Daily token budget of {budget} is used up.",
            )

    def _cap_output(self, max_tokens: int | None) -> int:
        cap = self.config.limits.max_output_tokens
        if not max_tokens or max_tokens <= 0:
            return cap
        return min(max_tokens, cap)

    # ------------------------------------------------------------- upstream

    async def chat(self, context: RequestContext, body: dict[str, Any]) -> ChatResult:
        """Call the provider for a complete answer, then do the accounting."""
        context.mark_upstream_start()
        waits = RetryWaits.start()
        try:
            result = await context.provider.chat(context.upstream_model, body)
        except self.UPSTREAM_ERRORS as exc:
            raise await self.fail(context, exc) from exc
        finally:
            context.retry_wait_s = waits.seconds
        context.mark_upstream_end()
        context.record_usage(result.prompt_tokens, result.completion_tokens)
        await self.finish(context)
        return result

    async def stream(
        self, context: RequestContext, body: dict[str, Any]
    ) -> AsyncIterator[StreamEvent]:
        """Stream the provider answer. The accounting runs when the stream ends."""
        context.mark_upstream_start()
        try:
            async for event in context.provider.stream(context.upstream_model, body):
                if event.delta:
                    self.observe_first_token(context)
                if event.prompt_tokens is not None:
                    context.record_usage(
                        event.prompt_tokens, event.completion_tokens or 0
                    )
                yield event
        except self.UPSTREAM_ERRORS as exc:
            context.status = "upstream_error"
            logger.warning(
                "Stream from provider %r failed: %s", context.provider.name, exc
            )
            yield StreamEvent(finish_reason="error")
        finally:
            context.mark_upstream_end()
            await self.finish(context)

    def observe_first_token(self, context: RequestContext) -> None:
        if context.first_token_seen:
            return
        context.first_token_seen = True
        if context.upstream_started_at:
            context.first_token_seconds = max(
                0.0,
                time.perf_counter()
                - context.upstream_started_at
                - context.retry_wait_s,
            )
        self.metrics.record_first_token(
            context, time.perf_counter() - context.started_at
        )

    async def fail(self, context: RequestContext, exc: Exception) -> GatewayError:
        """Record a failed upstream call and return the error for the client."""
        context.status = "upstream_error"
        context.mark_upstream_end()
        await self.finish(context)
        logger.warning(
            "Upstream error from provider %r (model %r): %s",
            context.provider.name,
            context.upstream_model,
            (
                f"{exc.status}: {exc.detail[:200]}"
                if isinstance(exc, UpstreamError)
                else type(exc).__name__
            ),
        )
        if isinstance(exc, UpstreamError):
            return GatewayError(502, "upstream_error", f"{exc.status}: {exc.detail}")
        return GatewayError(502, "upstream_unreachable", str(exc) or type(exc).__name__)

    async def finish(self, context: RequestContext) -> None:
        """Record metrics, token usage and the log line. Runs once per request."""
        if context.finished:
            return
        context.finished = True
        ended_at = time.perf_counter()
        # The slot goes back first, so an accounting error cannot keep it.
        if context.slot is not None:
            await self.slots.release(context.slot)
            self.metrics.record_slot_released(context.slot.provider)
            context.slot = None
        self.metrics.record_completion(context, ended_at)
        await self.limiter.add_tokens(context.key.name, context.total_tokens)
        logger.info(json.dumps(context.log_record(ended_at)))

    # ------------------------------------------------------------- helpers

    @classmethod
    def _raw_key(cls, request: Request) -> str | None:
        authorization = request.headers.get("authorization", "")
        if authorization.lower().startswith(cls.BEARER_PREFIX):
            return authorization[len(cls.BEARER_PREFIX) :].strip()
        return request.headers.get("x-api-key")
