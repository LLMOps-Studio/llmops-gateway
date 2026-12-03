"""FastAPI application.

Two API surfaces share one admission path (key, model allowlist, egress,
input size, rate limit, token budget) and one metrics path:

- ``/v1/*``: OpenAI-compatible, for new clients, CI and agents.
- ``/api/*``: Ollama-compatible, so labs that use an Ollama client route
  through the gateway by changing only ``OLLAMA_HOST``. Requests for an
  Ollama model pass through unchanged; requests for any other provider are
  translated, so an Ollama client can also call Groq, Anthropic or the mock.
"""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from . import metrics as m
from .config import GatewayConfig, load_config
from .egress import egress_allowed
from .keys import ANONYMOUS, ApiKey, KeyStore
from .limits import Limits, estimate_tokens, make_limits
from .providers import Provider, StreamEvent, UpstreamError, build_provider
from .providers.base import text_of

log = logging.getLogger("llmops_gateway")


class GatewayError(Exception):
    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        headers: dict[str, str] | None = None,
    ):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message
        self.headers = headers or {}


@dataclass
class Admitted:
    key: ApiKey
    alias: str
    provider: Provider
    upstream_model: str
    max_tokens: int
    t0: float
    t_up: float = 0.0
    t_up_end: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    status: str = "ok"
    extra: dict[str, Any] = field(default_factory=dict)


def _raw_key(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-key")


def create_app(
    cfg: GatewayConfig | None = None,
    keys: KeyStore | None = None,
    limits: Limits | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    cfg = cfg or load_config()
    keys = keys if keys is not None else KeyStore.from_file(cfg.keys_file)
    limits = limits or make_limits(os.getenv("VALKEY_URL"))
    providers: dict[str, Provider] = {}
    clients: list[httpx.AsyncClient] = []

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        for name, pcfg in cfg.providers.items():
            client = httpx.AsyncClient(timeout=pcfg.timeout_s, transport=transport)
            clients.append(client)
            providers[name] = build_provider(name, pcfg, client)
        if cfg.require_auth and len(keys) == 0:
            log.warning(
                "Authentication is on but no API keys are loaded (keys file: %r). "
                "Every LLM request will get HTTP 401.",
                cfg.keys_file,
            )
        yield
        for client in clients:
            await client.aclose()

    app = FastAPI(title="LLMOps Gateway", version="0.1.0", lifespan=lifespan)
    app.state.cfg = cfg

    @app.exception_handler(GatewayError)
    async def _gateway_error(_: Request, exc: GatewayError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status,
            content={
                "error": {"message": exc.message, "type": "gateway", "code": exc.code}
            },
            headers=exc.headers,
        )

    # ------------------------------------------------------------------ admission

    def authenticate(request: Request) -> ApiKey:
        found = keys.lookup(_raw_key(request))
        if found is not None:
            return found
        if not cfg.require_auth:
            return ANONYMOUS
        m.REJECTED_TOTAL.labels("none", "auth").inc()
        raise GatewayError(401, "invalid_api_key", "Missing or invalid API key.")

    def reject(key: ApiKey, status: int, code: str, msg: str, **kw: Any) -> None:
        m.REJECTED_TOTAL.labels(key.label, code).inc()
        raise GatewayError(status, code, msg, **kw)

    async def admit(
        request: Request, model: str, input_text: str, max_tokens: int | None
    ) -> Admitted:
        t0 = time.perf_counter()
        key = authenticate(request)
        if not model:
            reject(key, 400, "model_required", "The request has no model.")
        try:
            pname, pcfg, upstream = cfg.resolve(model)
        except KeyError:
            reject(key, 404, "model_not_found", f"Unknown model '{model}'.")
        if not key.allows_model(model):
            reject(key, 403, "model_not_allowed", f"Key may not use '{model}'.")
        if not egress_allowed(pcfg, cfg.egress):
            reject(
                key,
                403,
                "egress_blocked",
                f"Provider '{pname}' is outside the deployment and egress mode "
                f"is '{cfg.egress.mode}'.",
            )
        if estimate_tokens(input_text) > cfg.limits.max_input_tokens:
            reject(
                key,
                413,
                "input_too_large",
                f"Input exceeds {cfg.limits.max_input_tokens} tokens (approx.).",
            )
        rpm = key.rpm or cfg.limits.default_rpm
        if not await limits.hit(key.name, rpm):
            reject(
                key,
                429,
                "rate_limited",
                f"More than {rpm} requests per minute.",
                headers={"Retry-After": "60"},
            )
        budget = key.daily_tokens or cfg.limits.default_daily_tokens
        if await limits.tokens_used(key.name) >= budget:
            reject(
                key,
                429,
                "token_budget_exceeded",
                f"Daily token budget of {budget} is used up.",
            )
        cap = cfg.limits.max_output_tokens
        capped = cap if not max_tokens or max_tokens <= 0 else min(max_tokens, cap)
        return Admitted(
            key=key,
            alias=(
                model.removesuffix(":latest")
                if model.removesuffix(":latest") in cfg.models
                else model
            ),
            provider=providers[pname],
            upstream_model=upstream,
            max_tokens=capped,
            t0=t0,
        )

    async def finish(a: Admitted) -> None:
        end = time.perf_counter()
        labels = (a.alias, a.provider.name, a.key.label)
        m.REQUEST_SECONDS.labels(*labels, a.status).observe(end - a.t0)
        if a.t_up:
            up_end = a.t_up_end or end
            overhead = (a.t_up - a.t0) + max(0.0, end - up_end)
            m.GATEWAY_OVERHEAD_SECONDS.labels(a.provider.name).observe(overhead)
        m.TOKENS_TOTAL.labels(a.alias, a.key.label, "in").inc(a.prompt_tokens)
        m.TOKENS_TOTAL.labels(a.alias, a.key.label, "out").inc(a.completion_tokens)
        await limits.add_tokens(a.key.name, a.prompt_tokens + a.completion_tokens)
        log.info(
            json.dumps(
                {
                    "key": a.key.label,
                    "model": a.alias,
                    "provider": a.provider.name,
                    "status": a.status,
                    "seconds": round(end - a.t0, 4),
                    "prompt_tokens": a.prompt_tokens,
                    "completion_tokens": a.completion_tokens,
                }
            )
        )

    def upstream_failed(a: Admitted, exc: Exception) -> GatewayError:
        a.status = "upstream_error"
        if isinstance(exc, UpstreamError):
            return GatewayError(502, "upstream_error", f"{exc.status}: {exc.detail}")
        return GatewayError(502, "upstream_unreachable", str(exc) or type(exc).__name__)

    async def run_chat(a: Admitted, req: dict[str, Any]):
        a.t_up = time.perf_counter()
        try:
            result = await a.provider.chat(a.upstream_model, req)
        except (UpstreamError, httpx.HTTPError) as exc:
            a.t_up_end = time.perf_counter()
            await finish(a)
            raise upstream_failed(a, exc) from exc
        a.t_up_end = time.perf_counter()
        a.prompt_tokens, a.completion_tokens = (
            result.prompt_tokens,
            result.completion_tokens,
        )
        return result

    async def run_stream(
        a: Admitted, req: dict[str, Any]
    ) -> AsyncIterator[StreamEvent]:
        a.t_up = time.perf_counter()
        first = True
        try:
            async for ev in a.provider.stream(a.upstream_model, req):
                if first and ev.delta:
                    m.TTFT_SECONDS.labels(
                        a.alias, a.provider.name, a.key.label
                    ).observe(time.perf_counter() - a.t0)
                    first = False
                if ev.prompt_tokens is not None:
                    a.prompt_tokens = ev.prompt_tokens
                    a.completion_tokens = ev.completion_tokens or 0
                yield ev
        except (UpstreamError, httpx.HTTPError) as exc:
            a.status = "upstream_error"
            yield StreamEvent(finish_reason="error", delta="")
            log.warning("stream failed: %s", exc)
        finally:
            a.t_up_end = time.perf_counter()
            await finish(a)

    # ------------------------------------------------------------------ basics

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "healthy",
            "service": "llmops-gateway",
            "egress_mode": cfg.egress.mode,
            "providers": sorted(cfg.providers),
            "keys_loaded": len(keys),
        }

    @app.get("/metrics")
    async def prometheus_metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    # ------------------------------------------------------------------ /v1

    @app.get("/v1/models")
    async def v1_models(request: Request) -> dict[str, Any]:
        key = authenticate(request)
        names: dict[str, str] = {}
        for alias, spec in cfg.models.items():
            names[alias] = spec.provider
        if cfg.default_provider:
            try:
                for name in await providers[cfg.default_provider].list_models():
                    names.setdefault(name, cfg.default_provider)
            except (UpstreamError, httpx.HTTPError):
                pass
        data = [
            {"id": n, "object": "model", "owned_by": p}
            for n, p in sorted(names.items())
            if key.allows_model(n) and egress_allowed(cfg.providers[p], cfg.egress)
        ]
        return {"object": "list", "data": data}

    @app.post("/v1/chat/completions")
    async def v1_chat(request: Request):
        req = await request.json()
        messages = req.get("messages")
        if not isinstance(messages, list) or not messages:
            raise GatewayError(400, "messages_required", "messages must be a list.")
        text = "\n".join(text_of(x.get("content")) for x in messages)
        a = await admit(request, req.get("model", ""), text, req.get("max_tokens"))
        req = {**req, "max_tokens": a.max_tokens}
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not req.get("stream"):
            result = await run_chat(a, req)
            await finish(a)
            return {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": a.alias,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": result.content},
                        "finish_reason": result.finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": a.prompt_tokens,
                    "completion_tokens": a.completion_tokens,
                    "total_tokens": a.prompt_tokens + a.completion_tokens,
                },
            }

        include_usage = bool((req.get("stream_options") or {}).get("include_usage"))

        def chunk(delta: dict[str, Any], finish_reason: str | None) -> str:
            body = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": a.alias,
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": finish_reason}
                ],
            }
            return f"data: {json.dumps(body)}\n\n"

        async def sse() -> AsyncIterator[str]:
            yield chunk({"role": "assistant", "content": ""}, None)
            final = "stop"
            async for ev in run_stream(a, req):
                if ev.delta:
                    yield chunk({"content": ev.delta}, None)
                if ev.finish_reason:
                    final = ev.finish_reason
            yield chunk({}, final)
            if include_usage:
                usage = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": a.alias,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": a.prompt_tokens,
                        "completion_tokens": a.completion_tokens,
                        "total_tokens": a.prompt_tokens + a.completion_tokens,
                    },
                }
                yield f"data: {json.dumps(usage)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse(), media_type="text/event-stream")

    # ------------------------------------------------------------------ /api (Ollama)

    def ollama_provider() -> Provider:
        if (
            cfg.default_provider
            and cfg.providers[cfg.default_provider].kind == "ollama"
        ):
            return providers[cfg.default_provider]
        for name, pcfg in cfg.providers.items():
            if pcfg.kind == "ollama":
                return providers[name]
        raise GatewayError(404, "no_ollama", "No Ollama provider is configured.")

    def now_iso() -> str:
        return datetime.now(UTC).isoformat().replace("+00:00", "Z")

    def ollama_options_to_openai(body: dict[str, Any]) -> dict[str, Any]:
        opts = body.get("options") or {}
        out: dict[str, Any] = {}
        for k in ("temperature", "top_p", "seed", "stop"):
            if opts.get(k) is not None:
                out[k] = opts[k]
        if body.get("format") == "json":
            out["response_format"] = {"type": "json_object"}
        return out

    def requested_num_predict(body: dict[str, Any]) -> int | None:
        n = (body.get("options") or {}).get("num_predict")
        return n if isinstance(n, int) and n > 0 else None

    async def ollama_passthrough(
        a: Admitted, path: str, body: dict[str, Any], stream: bool
    ):
        body = {**body, "model": a.upstream_model}
        if path in ("/api/chat", "/api/generate"):
            body["options"] = {
                **(body.get("options") or {}),
                "num_predict": a.max_tokens,
            }
        url = f"{a.provider.cfg.base_url}{path}"
        client = a.provider.client
        a.t_up = time.perf_counter()

        def take_usage(d: dict[str, Any]) -> None:
            a.prompt_tokens = d.get("prompt_eval_count", 0) or a.prompt_tokens
            a.completion_tokens = d.get("eval_count", 0) or a.completion_tokens

        if not stream:
            try:
                resp = await client.post(url, json=body)
            except httpx.HTTPError as exc:
                await finish(a)
                raise upstream_failed(a, exc) from exc
            a.t_up_end = time.perf_counter()
            if resp.status_code >= 400:
                a.status = "upstream_error"
            else:
                try:
                    take_usage(resp.json())
                except ValueError:
                    pass
            await finish(a)
            return Response(
                content=resp.content,
                status_code=resp.status_code,
                media_type=resp.headers.get("content-type", "application/json"),
            )

        async def gen() -> AsyncIterator[bytes]:
            first = True
            try:
                async with client.stream("POST", url, json=body) as resp:
                    if resp.status_code >= 400:
                        a.status = "upstream_error"
                    async for line in resp.aiter_lines():
                        if not line.strip():
                            continue
                        if first:
                            m.TTFT_SECONDS.labels(
                                a.alias, a.provider.name, a.key.label
                            ).observe(time.perf_counter() - a.t0)
                            first = False
                        try:
                            d = json.loads(line)
                            if d.get("done"):
                                take_usage(d)
                        except ValueError:
                            pass
                        yield (line + "\n").encode()
            except httpx.HTTPError as exc:
                a.status = "upstream_error"
                yield (json.dumps({"error": str(exc), "done": True}) + "\n").encode()
            finally:
                a.t_up_end = time.perf_counter()
                await finish(a)

        return StreamingResponse(gen(), media_type="application/x-ndjson")

    async def ollama_translated(
        a: Admitted, req: dict[str, Any], stream: bool, shape: str
    ):
        """Serve an Ollama-format request from a non-Ollama provider."""

        def wrap(text: str, done: bool, reason: str | None = None) -> dict[str, Any]:
            d: dict[str, Any] = {
                "model": a.alias,
                "created_at": now_iso(),
                "done": done,
            }
            if shape == "chat":
                d["message"] = {"role": "assistant", "content": text}
            else:
                d["response"] = text
            if done:
                d["done_reason"] = reason or "stop"
                d["prompt_eval_count"] = a.prompt_tokens
                d["eval_count"] = a.completion_tokens
            return d

        if not stream:
            result = await run_chat(a, req)
            await finish(a)
            return wrap(result.content, True, result.finish_reason)

        async def gen() -> AsyncIterator[bytes]:
            reason = "stop"
            async for ev in run_stream(a, req):
                if ev.delta:
                    yield (json.dumps(wrap(ev.delta, False)) + "\n").encode()
                if ev.finish_reason:
                    reason = ev.finish_reason
            yield (json.dumps(wrap("", True, reason)) + "\n").encode()

        return StreamingResponse(gen(), media_type="application/x-ndjson")

    @app.get("/api/tags")
    async def api_tags(request: Request) -> dict[str, Any]:
        key = authenticate(request)
        provider = ollama_provider()
        try:
            resp = await provider.client.get(f"{provider.cfg.base_url}/api/tags")
            resp.raise_for_status()
            upstream = resp.json().get("models", [])
        except httpx.HTTPError as exc:
            raise GatewayError(502, "upstream_unreachable", str(exc)) from exc
        models = [x for x in upstream if key.allows_model(x.get("name", ""))]
        known = {x.get("name") for x in models}
        for alias, spec in cfg.models.items():
            if (
                alias not in known
                and key.allows_model(alias)
                and egress_allowed(cfg.providers[spec.provider], cfg.egress)
            ):
                models.append({"name": alias, "model": alias, "details": {}})
        return {"models": models}

    @app.post("/api/chat")
    async def api_chat(request: Request):
        body = await request.json()
        msgs = body.get("messages") or []
        text = "\n".join(text_of(x.get("content")) for x in msgs)
        a = await admit(
            request, body.get("model", ""), text, requested_num_predict(body)
        )
        stream = body.get("stream", True)
        if a.provider.cfg.kind == "ollama":
            return await ollama_passthrough(a, "/api/chat", body, stream)
        req = {
            "messages": [
                {"role": x.get("role", "user"), "content": text_of(x.get("content"))}
                for x in msgs
            ],
            "max_tokens": a.max_tokens,
            **ollama_options_to_openai(body),
        }
        return await ollama_translated(a, req, stream, "chat")

    @app.post("/api/generate")
    async def api_generate(request: Request):
        body = await request.json()
        prompt = body.get("prompt") or ""
        system = body.get("system") or ""
        a = await admit(
            request,
            body.get("model", ""),
            system + "\n" + prompt,
            requested_num_predict(body),
        )
        stream = body.get("stream", True)
        if a.provider.cfg.kind == "ollama":
            return await ollama_passthrough(a, "/api/generate", body, stream)
        if not prompt:
            # Ollama uses an empty prompt to load or unload a model.
            await finish(a)
            return {
                "model": a.alias,
                "created_at": now_iso(),
                "response": "",
                "done": True,
            }
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        req = {
            "messages": messages,
            "max_tokens": a.max_tokens,
            **ollama_options_to_openai(body),
        }
        return await ollama_translated(a, req, stream, "generate")

    @app.post("/api/embed")
    @app.post("/api/embeddings")
    async def api_embed(request: Request):
        body = await request.json()
        raw = body.get("input", body.get("prompt", ""))
        text = "\n".join(raw) if isinstance(raw, list) else str(raw)
        a = await admit(request, body.get("model", ""), text, None)
        if a.provider.cfg.kind != "ollama":
            await finish(a)
            raise GatewayError(400, "unsupported", "Embeddings need an Ollama model.")
        return await ollama_passthrough(a, request.url.path, body, False)

    @app.post("/api/show")
    async def api_show(request: Request):
        key = authenticate(request)
        body = await request.json()
        provider = ollama_provider()
        if not key.allows_model(body.get("model") or body.get("name") or ""):
            reject(key, 403, "model_not_allowed", "Key may not use this model.")
        resp = await provider.client.post(
            f"{provider.cfg.base_url}/api/show", json=body
        )
        return Response(resp.content, resp.status_code, media_type="application/json")

    @app.post("/api/pull")
    async def api_pull(request: Request):
        key = authenticate(request)
        if not key.admin:
            reject(key, 403, "admin_required", "Only admin keys may pull models.")
        body = await request.json()
        provider = ollama_provider()
        resp = await provider.client.post(
            f"{provider.cfg.base_url}/api/pull",
            json={**body, "stream": False},
            timeout=1800,
        )
        return Response(resp.content, resp.status_code, media_type="application/json")

    return app
