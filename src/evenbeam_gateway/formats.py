"""Response formats of the two API surfaces.

``OpenAIFormat`` builds chat completion bodies and server-sent events.
``OllamaFormat`` builds Ollama responses when a non-Ollama provider serves
an Ollama-format request, and maps Ollama request options.
"""

from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from .models import ChatResult, RequestContext


class OpenAIFormat:
    """Bodies and stream chunks of one OpenAI chat completion."""

    DONE = "data: [DONE]\n\n"

    def __init__(self, model: str) -> None:
        self.model = model
        self.completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        self.created = int(time.time())

    @staticmethod
    def usage(context: RequestContext) -> dict[str, int]:
        return {
            "prompt_tokens": context.prompt_tokens,
            "completion_tokens": context.completion_tokens,
            "total_tokens": context.total_tokens,
        }

    def completion(self, result: ChatResult, context: RequestContext) -> dict[str, Any]:
        return {
            **self._header("chat.completion"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": result.content},
                    "finish_reason": result.finish_reason,
                }
            ],
            "usage": self.usage(context),
        }

    def chunk(self, delta: dict[str, Any], finish_reason: str | None = None) -> str:
        choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
        return self._event(
            {**self._header("chat.completion.chunk"), "choices": [choice]}
        )

    def usage_chunk(self, context: RequestContext) -> str:
        """The last chunk: tokens, and the time with the provider. Both times
        leave out the waits for pacing, a slot and retries, so a client can
        measure the model and not the queue."""
        return self._event(
            {
                **self._header("chat.completion.chunk"),
                "choices": [],
                "usage": self.usage(context),
                "x_evenbeam": {
                    "upstream_s": context.upstream_seconds(),
                    "first_token_s": context.first_token_seconds,
                },
            }
        )

    def _header(self, object_type: str) -> dict[str, Any]:
        return {
            "id": self.completion_id,
            "object": object_type,
            "created": self.created,
            "model": self.model,
        }

    @staticmethod
    def _event(body: dict[str, Any]) -> str:
        return f"data: {json.dumps(body)}\n\n"


class OllamaFormat:
    """Ollama responses for one request, and Ollama request option mapping."""

    FORWARDED_OPTIONS = ("temperature", "top_p", "seed", "stop")

    def __init__(self, model: str, shape: Literal["chat", "generate"]) -> None:
        self.model = model
        self.shape = shape

    def message(
        self,
        text: str,
        done: bool = False,
        reason: str | None = None,
        context: RequestContext | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "created_at": self.now(),
            "done": done,
        }
        if self.shape == "chat":
            body["message"] = {"role": "assistant", "content": text}
        else:
            body["response"] = text
        if done:
            body["done_reason"] = reason or "stop"
            if context is not None:
                body["prompt_eval_count"] = context.prompt_tokens
                body["eval_count"] = context.completion_tokens
        return body

    def line(
        self,
        text: str,
        done: bool = False,
        reason: str | None = None,
        context: RequestContext | None = None,
    ) -> bytes:
        return self.encode(self.message(text, done, reason, context))

    @staticmethod
    def encode(body: dict[str, Any]) -> bytes:
        return (json.dumps(body) + "\n").encode()

    @classmethod
    def error_line(cls, message: str) -> bytes:
        return cls.encode({"error": message, "done": True})

    @classmethod
    def options_to_openai(cls, body: dict[str, Any]) -> dict[str, Any]:
        options = body.get("options") or {}
        mapped = {
            name: options[name]
            for name in cls.FORWARDED_OPTIONS
            if options.get(name) is not None
        }
        response_format = body.get("format")
        if response_format == "json":
            mapped["response_format"] = {"type": "json_object"}
        elif isinstance(response_format, dict):
            # Ollama structured output: the format is a JSON Schema.
            mapped["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": response_format},
            }
        return mapped

    @staticmethod
    def requested_max_tokens(body: dict[str, Any]) -> int | None:
        value = (body.get("options") or {}).get("num_predict")
        return value if isinstance(value, int) and value > 0 else None

    @staticmethod
    def usage_of(data: dict[str, Any]) -> tuple[int, int] | None:
        """Token usage of an Ollama response, if the response reports it."""
        if "prompt_eval_count" not in data and "eval_count" not in data:
            return None
        return data.get("prompt_eval_count", 0) or 0, data.get("eval_count", 0) or 0

    @staticmethod
    def now() -> str:
        return datetime.now(UTC).isoformat().replace("+00:00", "Z")
