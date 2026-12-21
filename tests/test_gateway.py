import json

import httpx
from conftest import auth, base_config
from fastapi.testclient import TestClient

from evenbeam_gateway.app import GatewayApp
from evenbeam_gateway.keys import KeyStore
from evenbeam_gateway.limits import MemoryRateLimiter

CHAT = {"messages": [{"role": "user", "content": "hello"}]}


def test_health_needs_no_key(make_client):
    with make_client() as c:
        r = c.get("/health")
    assert r.status_code == 200
    assert r.json()["keys_loaded"] == 3


def test_missing_or_wrong_key_is_401(make_client):
    with make_client() as c:
        assert (
            c.post("/v1/chat/completions", json={**CHAT, "model": "mock"}).status_code
            == 401
        )
        r = c.post(
            "/v1/chat/completions",
            json={**CHAT, "model": "mock"},
            headers={"Authorization": "Bearer llk_wrong"},
        )
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "invalid_api_key"


def test_anonymous_allowed_only_when_auth_is_off(make_client):
    with make_client(require_auth=False) as c:
        r = c.post("/v1/chat/completions", json={**CHAT, "model": "mock"})
    assert r.status_code == 200


def test_ollama_model_through_v1(make_client, upstreams):
    with make_client() as c:
        r = c.post(
            "/v1/chat/completions",
            json={**CHAT, "model": "qwen2.5:7b", "temperature": 0},
            headers=auth("ci"),
        )
    assert r.status_code == 200
    body = r.json()
    assert body["choices"][0]["message"]["content"] == "Hello"
    assert body["usage"] == {
        "prompt_tokens": 7,
        "completion_tokens": 2,
        "total_tokens": 9,
    }
    sent = json.loads(upstreams.requests[-1].content)
    assert sent["options"]["temperature"] == 0
    assert sent["options"]["num_predict"] == 256  # capped by limits


def test_max_tokens_is_capped(make_client, upstreams):
    with make_client() as c:
        c.post(
            "/v1/chat/completions",
            json={**CHAT, "model": "groq-llama", "max_tokens": 99999},
            headers=auth("ci"),
        )
    assert json.loads(upstreams.requests[-1].content)["max_tokens"] == 256


def test_openai_compat_alias_maps_model_and_usage(make_client, upstreams):
    with make_client() as c:
        r = c.post(
            "/v1/chat/completions",
            json={**CHAT, "model": "groq-llama"},
            headers=auth("ci"),
        )
    assert r.json()["choices"][0]["message"]["content"] == "Hi!"
    assert r.json()["model"] == "groq-llama"
    assert (
        json.loads(upstreams.requests[-1].content)["model"] == "llama-3.3-70b-versatile"
    )


def test_anthropic_maps_system_and_usage(make_client, upstreams):
    req = {
        "model": "claude",
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "hi"},
        ],
    }
    with make_client() as c:
        r = c.post("/v1/chat/completions", json=req, headers=auth("ci"))
    assert r.json()["choices"][0]["message"]["content"] == "Bonjour"
    assert r.json()["usage"]["total_tokens"] == 12
    sent = json.loads(upstreams.requests[-1].content)
    assert sent["system"] == "Be brief."
    assert sent["messages"] == [{"role": "user", "content": "hi"}]


def test_local_only_blocks_remote_providers(make_client, upstreams):
    with make_client(egress={"mode": "local-only"}) as c:
        r = c.post(
            "/v1/chat/completions",
            json={**CHAT, "model": "groq-llama"},
            headers=auth("ci"),
        )
        ok = c.post(
            "/v1/chat/completions", json={**CHAT, "model": "mock"}, headers=auth("ci")
        )
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "egress_blocked"
    assert not any("groq" in str(q.url) for q in upstreams.requests)
    assert ok.status_code == 200


def test_allowlist_mode_needs_host_in_list(make_client):
    with make_client(
        egress={"mode": "allowlist", "allowlist": ["api.anthropic.com"]}
    ) as c:
        r = c.post(
            "/v1/chat/completions",
            json={**CHAT, "model": "groq-llama"},
            headers=auth("ci"),
        )
    assert r.status_code == 403


def test_model_allowlist_per_key(make_client):
    with make_client() as c:
        r = c.post(
            "/v1/chat/completions",
            json={**CHAT, "model": "phi3:mini"},
            headers=auth("bot"),
        )
    assert r.status_code == 403
    assert r.json()["error"]["code"] == "model_not_allowed"


def test_unknown_alias_without_default_is_404(make_client):
    with make_client(default_provider="") as c:
        r = c.post(
            "/v1/chat/completions", json={**CHAT, "model": "nope"}, headers=auth("ci")
        )
    assert r.status_code == 404


def test_input_too_large_is_413(make_client):
    big = {"messages": [{"role": "user", "content": "x" * 5000}], "model": "mock"}
    with make_client() as c:
        r = c.post("/v1/chat/completions", json=big, headers=auth("ci"))
    assert r.status_code == 413


def test_rate_limit_returns_429_with_retry_after(make_client):
    with make_client() as c:
        codes = [
            c.post(
                "/v1/chat/completions",
                json={**CHAT, "model": "mock"},
                headers=auth("bot"),
            ).status_code
            for _ in range(4)
        ]
        last = c.post(
            "/v1/chat/completions", json={**CHAT, "model": "mock"}, headers=auth("bot")
        )
    assert codes[:3] == [200, 200, 200]
    assert codes[3] == 429
    assert last.headers["retry-after"] == "60"
    assert last.json()["error"]["code"] == "rate_limited"


def test_token_budget_blocks_when_used_up(make_client):
    big_answer_cfg = {"limits": {"max_input_tokens": 1000, "max_output_tokens": 256}}
    with make_client(**big_answer_cfg) as c:
        # Mock answers count roughly len/4 tokens; a long prompt uses the budget.
        long = {"messages": [{"role": "user", "content": "y" * 400}], "model": "mock"}
        first = c.post("/v1/chat/completions", json=long, headers=auth("bot"))
        second = c.post("/v1/chat/completions", json=long, headers=auth("bot"))
    assert first.status_code == 200
    assert second.status_code == 429
    assert second.json()["error"]["code"] == "token_budget_exceeded"


def test_v1_stream_ollama(make_client):
    with make_client() as c:
        r = c.post(
            "/v1/chat/completions",
            json={
                **CHAT,
                "model": "qwen2.5:7b",
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            headers=auth("ci"),
        )
    events = [x[6:] for x in r.text.split("\n\n") if x.startswith("data: ")]
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    text = "".join(
        ch["choices"][0]["delta"].get("content", "") for ch in chunks if ch["choices"]
    )
    assert text == "Hello"
    assert chunks[-1]["usage"]["total_tokens"] == 9
    timing = chunks[-1]["x_evenbeam"]
    assert 0 <= timing["first_token_s"] <= timing["upstream_s"]


def test_v1_stream_openai_compat(make_client):
    with make_client() as c:
        r = c.post(
            "/v1/chat/completions",
            json={**CHAT, "model": "groq-llama", "stream": True},
            headers=auth("ci"),
        )
    events = [x[6:] for x in r.text.split("\n\n") if x.startswith("data: ")]
    text = "".join(
        json.loads(e)["choices"][0]["delta"].get("content", "")
        for e in events[:-1]
        if json.loads(e)["choices"]
    )
    assert text == "Hi!"


def test_v1_models_respects_key_and_egress(make_client):
    with make_client(egress={"mode": "local-only"}) as c:
        ci = {m["id"] for m in c.get("/v1/models", headers=auth("ci")).json()["data"]}
        bot = {m["id"] for m in c.get("/v1/models", headers=auth("bot")).json()["data"]}
    assert {"mock", "qwen2.5:7b", "phi3:mini"} <= ci
    assert "groq-llama" not in ci
    assert bot == {"mock", "qwen2.5:7b"}


# ---------------------------------------------------------------- Ollama surface


def test_api_chat_passthrough_keeps_ollama_shape(make_client, upstreams):
    body = {"model": "qwen2.5:7b", "messages": CHAT["messages"], "stream": False}
    with make_client() as c:
        r = c.post("/api/chat", json=body, headers=auth("ci"))
    assert r.json()["message"]["content"] == "Hello"
    assert upstreams.requests[-1].url.path == "/api/chat"


def test_api_chat_stream_passthrough(make_client):
    body = {"model": "qwen2.5:7b", "messages": CHAT["messages"], "stream": True}
    with make_client() as c:
        r = c.post("/api/chat", json=body, headers=auth("ci"))
    lines = [json.loads(x) for x in r.text.splitlines() if x]
    assert "".join(x["message"]["content"] for x in lines) == "Hello"
    assert lines[-1]["done"] is True


def test_api_chat_translates_to_other_provider(make_client):
    body = {"model": "groq-llama", "messages": CHAT["messages"], "stream": False}
    with make_client() as c:
        r = c.post("/api/chat", json=body, headers=auth("ci"))
    d = r.json()
    assert d["message"]["content"] == "Hi!"
    assert d["done"] is True
    assert d["eval_count"] == 2


def test_api_generate_translated_stream_from_mock(make_client):
    body = {"model": "mock", "prompt": "ping", "stream": True}
    with make_client() as c:
        r = c.post("/api/generate", json=body, headers=auth("ci"))
    lines = [json.loads(x) for x in r.text.splitlines() if x]
    assert "".join(x.get("response", "") for x in lines) == "mock answer: ping"
    assert lines[-1]["done"] is True


def test_api_tags_filters_by_key_and_adds_aliases(make_client):
    with make_client(egress={"mode": "local-only"}) as c:
        names = {
            m["name"] for m in c.get("/api/tags", headers=auth("bot")).json()["models"]
        }
    assert names == {"qwen2.5:7b", "mock"}


def test_api_tags_alias_names_its_upstream_model_and_provider(make_client):
    with make_client(egress={"mode": "local-only"}) as c:
        models = c.get("/api/tags", headers=auth("bot")).json()["models"]
    alias = next(m for m in models if m["name"] == "mock")
    assert alias["model"] == "mock"
    assert alias["details"] == {"provider": "mock"}


def test_api_pull_needs_admin(make_client):
    with make_client() as c:
        r = c.post("/api/pull", json={"name": "phi3"}, headers=auth("ci"))
    assert r.status_code == 403


def test_x_api_key_header_is_accepted(make_client):
    with make_client() as c:
        r = c.get(
            "/api/tags", headers={"X-API-Key": "llk_ci_test_key_0000000000000000"}
        )
    assert r.status_code == 200


def test_metrics_expose_key_label(make_client):
    with make_client() as c:
        c.post(
            "/v1/chat/completions", json={**CHAT, "model": "mock"}, headers=auth("bot")
        )
        text = c.get("/metrics").text
    assert 'key="support/refund-bot"' in text
    assert "gateway_overhead_seconds" in text


def test_latest_suffix_resolves_alias(make_client):
    # Ollama clients send "mock:latest" for "mock".
    with make_client() as c:
        r = c.post(
            "/api/generate",
            json={"model": "mock:latest", "prompt": "x", "stream": False},
            headers=auth("bot"),
        )
    assert r.status_code == 200
    assert r.json()["response"] == "mock answer: x"


def test_warns_when_auth_on_and_no_keys(caplog, upstreams):
    app = GatewayApp(
        config=base_config(),
        keys=KeyStore([]),
        limiter=MemoryRateLimiter(),
        transport=httpx.MockTransport(upstreams),
    ).build()
    with caplog.at_level("WARNING", logger="evenbeam_gateway"), TestClient(app):
        pass
    assert "no API keys are loaded" in caplog.text


def test_upstream_error_is_502_and_recorded_as_error(make_client):
    # The fake upstream answers 404 for every path of an unknown host.
    providers = base_config().model_dump()["providers"]
    providers["ollama"]["base_url"] = "http://ollama-down"
    with make_client(providers=providers) as c:
        r = c.post(
            "/v1/chat/completions",
            json={**CHAT, "model": "qwen2.5:7b"},
            headers=auth("ci"),
        )
        metrics = c.get("/metrics").text
    assert r.status_code == 502
    assert r.json()["error"]["code"] == "upstream_error"
    assert 'status="upstream_error"' in metrics
    assert 'status="ok"' not in metrics
