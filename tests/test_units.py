import asyncio
import statistics

import pytest

from llmops_gateway.cli import main
from llmops_gateway.config import EgressConfig, GatewayConfig, ProviderConfig
from llmops_gateway.egress import egress_allowed
from llmops_gateway.keys import ApiKey, KeyStore, generate_key, hash_key
from llmops_gateway.limits import MemoryLimits, estimate_tokens
from llmops_gateway.providers.mock import MockProvider


def test_key_hash_lookup_and_globs():
    raw = generate_key()
    store = KeyStore([ApiKey(name="a", hash=hash_key(raw), models=["qwen2.5:*"])])
    key = store.lookup(raw)
    assert key is not None and key.allows_model("qwen2.5:7b")
    assert not key.allows_model("llama3:8b")
    assert store.lookup(raw + "x") is None
    assert store.lookup(None) is None


def test_keygen_prints_hash_not_key(capsys):
    assert main(["keygen", "--name", "bot", "--team", "support"]) == 0
    out = capsys.readouterr()
    assert "sha256:" in out.out
    assert "llk_" in out.err and "llk_" not in out.out.replace("prefix: llk_", "")


def test_egress_rules():
    local = ProviderConfig(kind="ollama", base_url="http://ollama:11434", local=True)
    remote = ProviderConfig(
        kind="openai_compat", base_url="https://api.groq.com/openai/v1"
    )
    assert egress_allowed(local, EgressConfig(mode="local-only"))
    assert not egress_allowed(remote, EgressConfig(mode="local-only"))
    assert egress_allowed(
        remote, EgressConfig(mode="allowlist", allowlist=["api.groq.com"])
    )
    assert not egress_allowed(remote, EgressConfig(mode="allowlist", allowlist=[]))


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
    from llmops_gateway.config import load_config

    cfg = load_config(p)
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
        lim = MemoryLimits()
        results = [await lim.hit("k", 2) for _ in range(3)]
        await lim.add_tokens("k", 10)
        await lim.add_tokens("k", -5)
        return results, await lim.tokens_used("k")

    results, used = asyncio.run(run())
    assert results == [True, True, False]
    assert used == 10


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd" * 10) == 10


def test_mock_latency_matches_configured_percentiles(monkeypatch):
    monkeypatch.setenv("MOCK_SEED", "7")
    cfg = ProviderConfig(kind="mock", local=True, latency_ms={"p50": 300, "p95": 900})
    mock = MockProvider("mock", cfg, client=None)
    samples = sorted(mock.sample_latency_s() * 1000 for _ in range(4000))
    p50 = statistics.median(samples)
    p95 = samples[int(0.95 * len(samples))]
    assert 270 < p50 < 330
    assert 800 < p95 < 1000
