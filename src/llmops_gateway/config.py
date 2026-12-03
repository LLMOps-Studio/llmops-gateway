"""Gateway configuration: providers, model aliases, egress and limits.

The configuration comes from one YAML file (``GATEWAY_CONFIG``). A few
values can be overridden with environment variables so that the same file
works in development, CI and production:

- ``EGRESS_MODE`` overrides ``egress.mode``.
- ``EGRESS_ALLOWLIST`` (comma-separated hosts) overrides ``egress.allowlist``.
- ``GATEWAY_KEYS_FILE`` overrides ``keys_file``.
- ``VALKEY_URL`` selects the Valkey backend for limits (else in-memory).
- ``<PROVIDER>_BASE_URL`` (upper-case provider name) overrides a provider URL.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

ProviderKind = Literal["ollama", "openai_compat", "anthropic", "mock"]


class LatencySpec(BaseModel):
    """Latency distribution of the mock provider, in milliseconds."""

    p50: float = 300.0
    p95: float = 900.0


class ProviderConfig(BaseModel):
    kind: ProviderKind
    base_url: str = ""
    api_key_env: str = ""
    # True when the provider runs inside the deployment (no data leaves it).
    local: bool = False
    timeout_s: float = 300.0
    latency_ms: LatencySpec = Field(default_factory=LatencySpec)

    @property
    def api_key(self) -> str:
        return os.getenv(self.api_key_env, "") if self.api_key_env else ""


class ModelAlias(BaseModel):
    provider: str
    # Upstream model name. Empty means "same as the alias".
    model: str = ""


class EgressConfig(BaseModel):
    mode: Literal["local-only", "allowlist"] = "local-only"
    allowlist: list[str] = []


class LimitsConfig(BaseModel):
    max_input_tokens: int = 8192
    max_output_tokens: int = 2048
    default_rpm: int = 60
    default_daily_tokens: int = 500_000


class GatewayConfig(BaseModel):
    providers: dict[str, ProviderConfig]
    models: dict[str, ModelAlias] = {}
    # Provider for model names that have no alias (e.g. any local Ollama model).
    default_provider: str = ""
    egress: EgressConfig = Field(default_factory=EgressConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    keys_file: str = ""
    # When False, requests without a key are accepted as an anonymous key.
    # Only for local development; the platform stack sets it to True.
    require_auth: bool = True

    @field_validator("default_provider")
    @classmethod
    def _known_default(cls, v: str, info) -> str:
        providers = info.data.get("providers", {})
        if v and v not in providers:
            raise ValueError(f"default_provider '{v}' is not in providers")
        return v

    def resolve(self, model: str) -> tuple[str, ProviderConfig, str]:
        """Return (provider name, provider config, upstream model) for a model."""
        alias = self.models.get(model)
        if alias is None and model.endswith(":latest"):
            # Ollama clients add ":latest" to names without a tag.
            alias = self.models.get(model.removesuffix(":latest"))
        if alias is not None:
            name = alias.provider
            upstream = alias.model or model.removesuffix(":latest")
        elif self.default_provider:
            name = self.default_provider
            upstream = model
        else:
            raise KeyError(model)
        if name not in self.providers:
            raise KeyError(model)
        return name, self.providers[name], upstream


def _apply_env(cfg: GatewayConfig) -> GatewayConfig:
    if mode := os.getenv("EGRESS_MODE"):
        cfg.egress.mode = mode  # type: ignore[assignment]
        cfg.egress = EgressConfig.model_validate(cfg.egress.model_dump())
    if allow := os.getenv("EGRESS_ALLOWLIST"):
        cfg.egress.allowlist = [h.strip() for h in allow.split(",") if h.strip()]
    if keys := os.getenv("GATEWAY_KEYS_FILE"):
        cfg.keys_file = keys
    if (req := os.getenv("GATEWAY_REQUIRE_AUTH")) is not None:
        cfg.require_auth = req.strip().lower() not in ("0", "false", "no")
    for name, provider in cfg.providers.items():
        env = f"{name.upper().replace('-', '_')}_BASE_URL"
        if url := os.getenv(env):
            provider.base_url = url
    return cfg


def load_config(path: str | Path | None = None) -> GatewayConfig:
    path = path or os.getenv("GATEWAY_CONFIG", "config/gateway.yaml")
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return _apply_env(GatewayConfig.model_validate(data))
