"""Ollama-compatible surface: ``/api/*``.

Labs that use an Ollama client route through the gateway by changing only
``OLLAMA_HOST``. Requests for an Ollama model pass through unchanged
(except the model name and the output cap). Requests for any other
provider are translated, so an Ollama client can also call Groq, Anthropic
or the mock.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi import APIRouter, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from ..errors import GatewayError
from ..formats import OllamaFormat
from ..models import ChatMessages, RequestContext
from ..providers import OllamaProvider
from ..service import GatewayService


class OllamaRoutes:
    NDJSON = "application/x-ndjson"
    JSON = "application/json"
    # Paths whose output size the gateway caps with options.num_predict.
    GENERATION_PATHS = ("/chat", "/generate")
    PULL_TIMEOUT_S = 1800

    def __init__(self, service: GatewayService) -> None:
        self.service = service
        self.router = APIRouter(prefix="/api", tags=["ollama"])
        routes = [
            ("/tags", self.list_tags, "GET"),
            ("/chat", self.chat, "POST"),
            ("/generate", self.generate, "POST"),
            ("/embed", self.embed, "POST"),
            ("/embeddings", self.embed, "POST"),
            ("/show", self.show, "POST"),
            ("/pull", self.pull, "POST"),
        ]
        for path, endpoint, method in routes:
            self.router.add_api_route(
                path, endpoint, methods=[method], response_model=None
            )

    # ------------------------------------------------------------- endpoints

    async def list_tags(self, request: Request) -> dict[str, Any]:
        key = self.service.authenticate(request)
        provider = self.service.ollama_provider()
        try:
            upstream = await provider.list_tags()
        except self.service.UPSTREAM_ERRORS as exc:
            raise GatewayError(502, "upstream_unreachable", str(exc)) from exc
        models = [m for m in upstream if key.allows_model(m.get("name", ""))]
        known = {m.get("name") for m in models}
        for alias, spec in self.service.config.models.items():
            if alias not in known and self.service.is_visible(
                key, alias, spec.provider
            ):
                # "model" is the upstream name, so a client can see what an
                # alias resolves to (and find its digest when it is Ollama's).
                models.append(
                    {
                        "name": alias,
                        "model": spec.model or alias,
                        "details": {"provider": spec.provider},
                    }
                )
        return {"models": models}

    async def chat(self, request: Request) -> Response | dict[str, Any]:
        body = await request.json()
        messages = body.get("messages") or []
        context = await self.service.admit(
            request,
            body.get("model", ""),
            ChatMessages.join_text(messages),
            OllamaFormat.requested_max_tokens(body),
        )
        stream = body.get("stream", True)
        if context.provider.is_ollama:
            return await self._forward(context, "/chat", body, stream)
        upstream_body = {
            "messages": ChatMessages.normalize(messages),
            "max_tokens": context.max_tokens,
            **OllamaFormat.options_to_openai(body),
        }
        response = OllamaFormat(context.alias, "chat")
        return await self._translate(context, upstream_body, stream, response)

    async def generate(self, request: Request) -> Response | dict[str, Any]:
        body = await request.json()
        prompt = body.get("prompt") or ""
        system = body.get("system") or ""
        context = await self.service.admit(
            request,
            body.get("model", ""),
            f"{system}\n{prompt}",
            OllamaFormat.requested_max_tokens(body),
        )
        stream = body.get("stream", True)
        if context.provider.is_ollama:
            return await self._forward(context, "/generate", body, stream)
        response = OllamaFormat(context.alias, "generate")
        if not prompt:
            # Ollama uses an empty prompt to load or unload a model.
            await self.service.finish(context)
            return response.message("", done=True, reason="load")
        messages = [{"role": "system", "content": system}] if system else []
        messages.append({"role": "user", "content": prompt})
        upstream_body = {
            "messages": messages,
            "max_tokens": context.max_tokens,
            **OllamaFormat.options_to_openai(body),
        }
        return await self._translate(context, upstream_body, stream, response)

    async def embed(self, request: Request) -> Response:
        body = await request.json()
        raw_input = body.get("input", body.get("prompt", ""))
        text = "\n".join(raw_input) if isinstance(raw_input, list) else str(raw_input)
        context = await self.service.admit(request, body.get("model", ""), text, None)
        if not context.provider.is_ollama:
            await self.service.finish(context)
            raise GatewayError(400, "unsupported", "Embeddings need an Ollama model.")
        path = request.url.path.removeprefix(self.router.prefix)
        return await self._forward(context, path, body, stream=False)

    async def show(self, request: Request) -> Response:
        key = self.service.authenticate(request)
        body = await request.json()
        self.service.require_model(key, body.get("model") or body.get("name") or "")
        response = await self.service.ollama_provider().post_raw("/show", body)
        return self._raw_response(response)

    async def pull(self, request: Request) -> Response:
        key = self.service.authenticate(request)
        self.service.require_admin(key)
        body = {**(await request.json()), "stream": False}
        response = await self.service.ollama_provider().post_raw(
            "/pull", body, timeout=self.PULL_TIMEOUT_S
        )
        return self._raw_response(response)

    # ------------------------------------------------------------- passthrough

    async def _forward(
        self,
        context: RequestContext,
        path: str,
        body: dict[str, Any],
        stream: bool,
    ) -> Response:
        """Send an Ollama request to the Ollama provider without translation."""
        provider = context.provider
        assert isinstance(provider, OllamaProvider)
        upstream_body = self._upstream_body(context, path, body)
        if stream:
            lines = self._forward_stream(context, provider, path, upstream_body)
            return StreamingResponse(lines, media_type=self.NDJSON)

        context.mark_upstream_start()
        try:
            response = await provider.post_raw(path, upstream_body)
        except httpx.HTTPError as exc:
            raise await self.service.fail(context, exc) from exc
        context.mark_upstream_end()
        if response.status_code >= 400:
            context.status = "upstream_error"
        else:
            self._record_usage(context, response.content)
        await self.service.finish(context)
        return self._raw_response(response, context.timing_headers())

    async def _forward_stream(
        self,
        context: RequestContext,
        provider: OllamaProvider,
        path: str,
        body: dict[str, Any],
    ) -> AsyncIterator[bytes]:
        context.mark_upstream_start()
        try:
            async with provider.open_stream(path, body) as response:
                if response.status_code >= 400:
                    context.status = "upstream_error"
                async for line in response.aiter_lines():
                    if not line.strip():
                        continue
                    self.service.observe_first_token(context)
                    self._record_usage(context, line)
                    yield (line + "\n").encode()
        except httpx.HTTPError as exc:
            context.status = "upstream_error"
            yield OllamaFormat.error_line(str(exc))
        finally:
            context.mark_upstream_end()
            await self.service.finish(context)

    def _upstream_body(
        self, context: RequestContext, path: str, body: dict[str, Any]
    ) -> dict[str, Any]:
        upstream_body = {**body, "model": context.upstream_model}
        if path in self.GENERATION_PATHS:
            upstream_body["options"] = {
                **(body.get("options") or {}),
                "num_predict": context.max_tokens,
            }
        return upstream_body

    @staticmethod
    def _record_usage(context: RequestContext, raw: str | bytes) -> None:
        try:
            data = json.loads(raw)
        except ValueError:
            return
        if isinstance(data, dict) and (usage := OllamaFormat.usage_of(data)):
            context.record_usage(*usage)

    @classmethod
    def _raw_response(
        cls, response: httpx.Response, headers: dict[str, str] | None = None
    ) -> Response:
        return Response(
            content=response.content,
            status_code=response.status_code,
            media_type=response.headers.get("content-type", cls.JSON),
            headers=headers,
        )

    # ------------------------------------------------------------- translation

    async def _translate(
        self,
        context: RequestContext,
        body: dict[str, Any],
        stream: bool,
        response: OllamaFormat,
    ) -> Response | dict[str, Any]:
        """Serve an Ollama-format request from a non-Ollama provider."""
        if not stream:
            result = await self.service.chat(context, body)
            return JSONResponse(
                response.message(
                    result.content,
                    done=True,
                    reason=result.finish_reason,
                    context=context,
                ),
                headers=context.timing_headers(),
            )
        lines = self._translate_stream(context, body, response)
        return StreamingResponse(lines, media_type=self.NDJSON)

    async def _translate_stream(
        self,
        context: RequestContext,
        body: dict[str, Any],
        response: OllamaFormat,
    ) -> AsyncIterator[bytes]:
        finish_reason = "stop"
        async for event in self.service.stream(context, body):
            if event.delta:
                yield response.line(event.delta)
            if event.finish_reason:
                finish_reason = event.finish_reason
        yield response.line("", done=True, reason=finish_reason, context=context)
