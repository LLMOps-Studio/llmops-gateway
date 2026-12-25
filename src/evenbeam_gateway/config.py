"""Gateway configuration: providers, model aliases, egress and limits.

The configuration comes from one YAML file (``GATEWAY_CONFIG``). Some
values can be overridden with environment variables, so that the same file
works in development, CI and production:

- ``EGRESS_MODE`` overrides ``egress.mode``.
- ``EGRESS_ALLOWLIST`` (comma-separated hosts) overrides ``egress.allowlist``.
- ``GATEWAY_KEYS_FILE`` overrides ``keys_file``.
- ``GATEWAY_STATE_FILE`` overrides ``state_file``; its egress allowlist, set
  through ``PUT /admin/egress``, overrides the allowlist of the file and of
  ``EGRESS_ALLOWLIST``.
- ``GATEWAY_SECRET_FILE`` is the file with the secret that encrypts the provider
  keys of the state file. Default: ``secret.key`` next to the state file.
- ``EGRESS_LOCKED=1`` keeps the egress mode: an admin cannot change it.
- ``GATEWAY_REQUIRE_AUTH`` overrides ``require_auth``.
- ``<PROVIDER>_BASE_URL`` (upper-case provider name) overrides a provider URL.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import ClassVar, Literal

import yaml
from pydantic import BaseModel, Field, ValidationInfo, field_validator

from .models import EgressMode, ModelRoute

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
    # In-flight requests to this provider over all gateway replicas.
    # None: no limit. A local Ollama on one GPU serves about 2 well.
    max_concurrency: int | None = Field(default=None, ge=1)
    # How long a request waits for a free slot before it gets 429.
    queue_timeout_s: float = Field(default=30.0, ge=0)
    # Request starts per minute to this provider over all replicas. The
    # gateway spaces the requests, so a free tier does not refuse them.
    # A request waits up to queue_timeout_s for its turn, then gets 429.
    rpm: int | None = Field(default=None, ge=1)
    # Retries after a 429 or 5xx of the provider (free API tiers limit
    # requests per minute). 0: the error goes to the caller at once.
    max_retries: int = Field(default=0, ge=0)
    # A Retry-After longer than this stops the retries.
    max_retry_wait_s: float = Field(default=30.0, ge=0)

    # A key that an admin entered in the app; it wins over api_key_env.
    stored_key: str | None = Field(default=None, exclude=True, repr=False)
    # True: an admin added the server in the app.
    added: bool = False

    @property
    def lease_s(self) -> float:
        """Upper bound of one request's slot; ends slots of dead replicas."""
        return self.timeout_s + 60.0

    @property
    def api_key(self) -> str:
        if self.stored_key is not None:
            return self.stored_key
        return os.getenv(self.api_key_env, "") if self.api_key_env else ""


class ModelAlias(BaseModel):
    provider: str
    # Upstream model name. Empty means "same as the alias".
    model: str = ""


class EgressConfig(BaseModel):
    mode: EgressMode = "local-only"
    allowlist: list[str] = []


class LimitsConfig(BaseModel):
    max_input_tokens: int = 8192
    max_output_tokens: int = 2048
    default_rpm: int = 60
    default_daily_tokens: int = 500_000


class GatewayConfig(BaseModel):
    DEFAULT_PATH: ClassVar[str] = "config/gateway.yaml"
    LATEST_SUFFIX: ClassVar[str] = ":latest"

    providers: dict[str, ProviderConfig]
    models: dict[str, ModelAlias] = {}
    # Provider for model names that have no alias (e.g. any local Ollama model).
    default_provider: str = ""
    egress: EgressConfig = Field(default_factory=EgressConfig)
    limits: LimitsConfig = Field(default_factory=LimitsConfig)
    keys_file: str = ""
    # A writable JSON file for changes made through the admin API. Empty:
    # changes last until the gateway restarts.
    state_file: str = ""
    secret_file: str = ""
    # True: an admin cannot change the egress mode in the app.
    egress_locked: bool = False
    # When False, requests without a key are accepted as an anonymous key.
    # Only for local development; the platform stack sets it to True.
    require_auth: bool = True

    @field_validator("default_provider")
    @classmethod
    def _default_provider_is_known(cls, value: str, info: ValidationInfo) -> str:
        if value and value not in info.data.get("providers", {}):
            raise ValueError(f"default_provider '{value}' is not in providers")
        return value

    @classmethod
    def load(cls, path: str | Path | None = None) -> GatewayConfig:
        """Read the YAML file, then apply the environment overrides."""
        path = path or os.getenv("GATEWAY_CONFIG", cls.DEFAULT_PATH)
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        config = cls.model_validate(data)
        config.apply_env()
        return config

    def apply_env(self) -> None:
        if mode := os.getenv("EGRESS_MODE"):
            self.egress = EgressConfig(mode=mode, allowlist=self.egress.allowlist)
        if allowlist := os.getenv("EGRESS_ALLOWLIST"):
            hosts = [host.strip() for host in allowlist.split(",") if host.strip()]
            self.egress = EgressConfig(mode=self.egress.mode, allowlist=hosts)
        if keys_file := os.getenv("GATEWAY_KEYS_FILE"):
            self.keys_file = keys_file
        if state_file := os.getenv("GATEWAY_STATE_FILE"):
            self.state_file = state_file
        if secret_file := os.getenv("GATEWAY_SECRET_FILE"):
            self.secret_file = secret_file
        if (locked := os.getenv("EGRESS_LOCKED")) is not None:
            self.egress_locked = locked.strip().lower() in ("1", "true", "yes")
        if (require_auth := os.getenv("GATEWAY_REQUIRE_AUTH")) is not None:
            self.require_auth = require_auth.strip().lower() not in ("0", "false", "no")
        for name, provider in self.providers.items():
            variable = f"{name.upper().replace('-', '_')}_BASE_URL"
            if base_url := os.getenv(variable):
                provider.base_url = base_url

    @property
    def secret_path(self) -> str:
        if self.secret_file or not self.state_file:
            return self.secret_file
        return str(Path(self.state_file).with_name("secret.key"))

    def alias_name(self, model: str) -> str:
        """Return the alias for ``model``. Ollama clients add ':latest'."""
        if model in self.models:
            return model
        short = model.removesuffix(self.LATEST_SUFFIX)
        return short if short in self.models else model

    def resolve(self, model: str) -> ModelRoute:
        """Return the route of a model. Raise KeyError for an unknown model."""
        alias = self.alias_name(model)
        spec = self.models.get(alias)
        if spec is not None:
            provider_name = spec.provider
            upstream_model = spec.model or alias
        elif self.default_provider:
            provider_name = self.default_provider
            upstream_model = model
        else:
            raise KeyError(model)
        if provider_name not in self.providers:
            raise KeyError(model)
        return ModelRoute(
            alias=alias,
            provider_name=provider_name,
            provider=self.providers[provider_name],
            upstream_model=upstream_model,
        )
