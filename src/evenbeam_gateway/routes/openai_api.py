"""OpenAI-compatible surface: ``/v1/models`` and ``/v1/chat/completions``."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from ..errors import GatewayError
from ..formats import OpenAIFormat
from ..models import ChatMessages, RequestContext
from ..service import GatewayService


class OpenAIRoutes:
    def __init__(self, service: GatewayService) -> None:
        self.service = service
        self.router = APIRouter(prefix="/v1", tags=["openai"])
        self.router.add_api_route("/models", self.list_models, methods=["GET"])
        self.router.add_api_route(
            "/chat/completions",
            self.chat_completions,
            methods=["POST"],
            response_model=None,
        )

    async def list_models(self, request: Request) -> dict[str, Any]:
        key = self.service.authenticate(request)
        owners = await self.service.model_owners()
        data = [
            {"id": name, "object": "model", "owned_by": provider}
            for name, provider in sorted(owners.items())
            if self.service.is_visible(key, name, provider)
        ]
        return {"object": "list", "data": data}

    async def chat_completions(
        self, request: Request
    ) -> JSONResponse | StreamingResponse:
        body = await request.json()
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise GatewayError(400, "messages_required", "messages must be a list.")
        context = await self.service.admit(
            request,
            body.get("model", ""),
            ChatMessages.join_text(messages),
            body.get("max_tokens"),
        )
        upstream_body = {**body, "max_tokens": context.max_tokens}
        response = OpenAIFormat(context.alias)

        if not body.get("stream"):
            result = await self.service.chat(context, upstream_body)
            return JSONResponse(
                response.completion(result, context), headers=context.timing_headers()
            )

        include_usage = bool((body.get("stream_options") or {}).get("include_usage"))
        events = self._events(context, upstream_body, response, include_usage)
        return StreamingResponse(events, media_type="text/event-stream")

    async def _events(
        self,
        context: RequestContext,
        body: dict[str, Any],
        response: OpenAIFormat,
        include_usage: bool,
    ) -> AsyncIterator[str]:
        yield response.chunk({"role": "assistant", "content": ""})
        finish_reason = "stop"
        async for event in self.service.stream(context, body):
            if event.delta:
                yield response.chunk({"content": event.delta})
            if event.finish_reason:
                finish_reason = event.finish_reason
        yield response.chunk({}, finish_reason)
        if include_usage:
            yield response.usage_chunk(context)
        yield response.DONE
