import asyncio
import statistics

import pytest

from evenbeam_gateway.cli import GatewayCLI
from evenbeam_gateway.config import EgressConfig, GatewayConfig, ProviderConfig
from evenbeam_gateway.egress import EgressPolicy
from evenbeam_gateway.keys import KeyStore
from evenbeam_gateway.limits import MemoryRateLimiter, TokenEstimator
from evenbeam_gateway.models import ApiKey, ChatMessages
from evenbeam_gateway.providers import MockProvider


def test_key_hash_lookup_and_globs():
    raw = KeyStore.generate_key()
    store = KeyStore(
        [ApiKey(name="a", hash=KeyStore.hash_key(raw), models=["qwen2.5:*"])]
    )
    key = store.lookup(raw)
    assert key is not None and key.allows_model("qwen2.5:7b")
    assert not key.allows_model("llama3:8b")
    assert store.lookup(raw + "x") is None
    assert store.lookup(None) is None


def test_keygen_prints_hash_not_key(capsys):
    assert GatewayCLI().run(["keygen", "--name", "bot", "--team", "support"]) == 0
    out = capsys.readouterr()
    assert "sha256:" in out.out
    assert "llk_" in out.err and "llk_" not in out.out.replace("prefix: llk_", "")


def test_egress_rules():
    local = ProviderConfig(kind="ollama", base_url="http://ollama:11434", local=True)
    remote = ProviderConfig(
        kind="openai_compat", base_url="https://api.groq.com/openai/v1"
    )
    local_only = EgressPolicy(EgressConfig(mode="local-only"))
    listed = EgressPolicy(EgressConfig(mode="allowlist", allowlist=["api.groq.com"]))
    empty = EgressPolicy(EgressConfig(mode="allowlist", allowlist=[]))
    assert local_only.allows(local)
    assert not local_only.allows(remote)
    assert listed.allows(remote)
    assert not empty.allows(remote)


def test_env_overrides(monkeypatch, tmp_path):
    p = tmp_path / "g.yaml"
    p.write_text(
        "providers:\n  ollama: {kind: ollama, base_url: http://x, local: true}\n"
        "default_provider: ollama\n"
    )
    monkeypatch.setenv("EGRESS_MODE", "allowlist")
    monkeypatch.setenv("EGRESS_ALLOWLIST", "a.com, b.com")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://host:11434")
    monkeypatch.setenv("GATEWAY_REQUIRE_AUTH", "false")
    cfg = GatewayConfig.load(p)
    assert cfg.egress.mode == "allowlist"
    assert cfg.egress.allowlist == ["a.com", "b.com"]
    assert cfg.providers["ollama"].base_url == "http://host:11434"
    assert cfg.require_auth is False


def test_unknown_default_provider_is_rejected():
    with pytest.raises(ValueError):
        GatewayConfig.model_validate(
            {"providers": {"m": {"kind": "mock"}}, "default_provider": "x"}
        )


def test_memory_rate_limit_window():
    async def run():
        lim = MemoryRateLimiter()
        results = [await lim.hit("k", 2) for _ in range(3)]
        await lim.add_tokens("k", 10)
        await lim.add_tokens("k", -5)
        return results, await lim.tokens_used("k")

    results, used = asyncio.run(run())
    assert results == [True, True, False]
    assert used == 10


def test_estimate_tokens():
    assert TokenEstimator.estimate("") == 0
    assert TokenEstimator.estimate("abcd" * 10) == 10


def test_mock_latency_matches_configured_percentiles(monkeypatch):
    monkeypatch.setenv("MOCK_SEED", "7")
    cfg = ProviderConfig(kind="mock", local=True, latency_ms={"p50": 300, "p95": 900})
    mock = MockProvider("mock", cfg)
    samples = sorted(mock.sample_latency_s() * 1000 for _ in range(4000))
    p50 = statistics.median(samples)
    p95 = samples[int(0.95 * len(samples))]
    assert 270 < p50 < 330
    assert 800 < p95 < 1000


def test_resolve_and_alias_name():
    cfg = GatewayConfig.model_validate(
        {
            "providers": {
                "ollama": {"kind": "ollama", "local": True},
                "mock": {"kind": "mock", "local": True},
            },
            "default_provider": "ollama",
            "models": {"mock": {"provider": "mock"}},
        }
    )
    assert cfg.resolve("mock:latest").alias == "mock"
    assert cfg.resolve("mock:latest").upstream_model == "mock"
    route = cfg.resolve("qwen2.5:7b")
    assert (route.provider_name, route.upstream_model) == ("ollama", "qwen2.5:7b")


def test_chat_messages_text():
    parts = [
        {"type": "text", "text": "a"},
        {"type": "image_url"},
        {"type": "text", "text": "b"},
    ]
    assert ChatMessages.text_of(parts) == "ab"
    assert ChatMessages.normalize([{"content": "x"}]) == [
        {"role": "user", "content": "x"}
    ]
