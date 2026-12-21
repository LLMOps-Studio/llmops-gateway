import json

import httpx
import pytest
from fastapi.testclient import TestClient

from evenbeam_gateway.app import GatewayApp
from evenbeam_gateway.config import GatewayConfig
from evenbeam_gateway.keys import KeyStore
from evenbeam_gateway.limits import MemoryRateLimiter
from evenbeam_gateway.models import ApiKey

RAW = {
    "ci": "llk_ci_test_key_0000000000000000",
    "bot": "llk_refund_bot_key_00000000000000",
    "admin": "llk_admin_key_000000000000000000",
}


def keystore() -> KeyStore:
    return KeyStore(
        [
            ApiKey(name="ci", hash=KeyStore.hash_key(RAW["ci"]), team="*", rpm=1000),
            ApiKey(
                name="refund-bot",
                hash=KeyStore.hash_key(RAW["bot"]),
                team="support",
                agent="refund-bot",
                models=["qwen2.5:*", "mock"],
                rpm=3,
                daily_tokens=50,
            ),
            ApiKey(
                name="admin", hash=KeyStore.hash_key(RAW["admin"]), admin=True, rpm=1000
            ),
        ]
    )


def base_config(**over) -> GatewayConfig:
    data = {
        "providers": {
            "ollama": {"kind": "ollama", "base_url": "http://ollama", "local": True},
            "mock": {
                "kind": "mock",
                "local": True,
                "latency_ms": {"p50": 0, "p95": 0},
            },
            "groq": {
                "kind": "openai_compat",
                "base_url": "https://api.groq.com/openai/v1",
                "local": False,
            },
            "anthropic": {
                "kind": "anthropic",
                "base_url": "https://api.anthropic.com",
                "local": False,
            },
        },
        "default_provider": "ollama",
        "models": {
            "mock": {"provider": "mock"},
            "groq-llama": {"provider": "groq", "model": "llama-3.3-70b-versatile"},
            "claude": {"provider": "anthropic", "model": "claude-haiku-5-5"},
        },
        "egress": {
            "mode": "allowlist",
            "allowlist": ["api.groq.com", "api.anthropic.com"],
        },
        "limits": {"max_input_tokens": 1000, "max_output_tokens": 256},
    }
    data.update(over)
    return GatewayConfig.model_validate(data)


class FakeUpstreams:
    """One httpx transport that answers like Ollama, OpenAI and Anthropic."""

    def __init__(self):
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        body = json.loads(request.content or b"{}") if request.method == "POST" else {}
        if url == "http://ollama/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5:7b"}, {"name": "phi3:mini"}]}
            )
        if url == "http://ollama/api/chat":
            if body.get("stream"):
                lines = [
                    {"message": {"content": "Hel"}, "done": False},
                    {"message": {"content": "lo"}, "done": False},
                    {
                        "message": {"content": ""},
                        "done": True,
                        "prompt_eval_count": 7,
                        "eval_count": 2,
                    },
                ]
                return httpx.Response(
                    200, content="\n".join(json.dumps(x) for x in lines).encode()
                )
            return httpx.Response(
                200,
                json={
                    "model": body["model"],
                    "message": {"role": "assistant", "content": "Hello"},
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 7,
                    "eval_count": 2,
                },
            )
        if url == "http://ollama/api/generate":
            return httpx.Response(
                200,
                json={
                    "response": "gen",
                    "done": True,
                    "prompt_eval_count": 3,
                    "eval_count": 1,
                },
            )
        if url == "https://api.groq.com/openai/v1/chat/completions":
            if body.get("stream"):
                events = [
                    {"choices": [{"delta": {"content": "Hi"}, "finish_reason": None}]},
                    {"choices": [{"delta": {"content": "!"}, "finish_reason": "stop"}]},
                    {
                        "choices": [],
                        "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                    },
                ]
                text = (
                    "".join(f"data: {json.dumps(e)}\n\n" for e in events)
                    + "data: [DONE]\n\n"
                )
                return httpx.Response(200, content=text.encode())
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Hi!"}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 2},
                },
            )
        if url == "https://api.anthropic.com/v1/messages":
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": "Bonjour"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 9, "output_tokens": 3},
                },
            )
        return httpx.Response(404, json={"error": "not found"})


@pytest.fixture
def upstreams():
    return FakeUpstreams()


@pytest.fixture
def make_client(upstreams):
    def _make(**cfg_over) -> TestClient:
        app = GatewayApp(
            config=base_config(**cfg_over),
            keys=keystore(),
            limiter=MemoryRateLimiter(),
            transport=httpx.MockTransport(upstreams),
        ).build()
        return TestClient(app)

    return _make


def auth(name: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {RAW[name]}"}
