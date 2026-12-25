"""Data models shared by the gateway modules."""

from __future__ import annotations

import fnmatch
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal

from pydantic import BaseModel, Field, SecretStr, field_validator

if TYPE_CHECKING:
    from .concurrency import SlotLease
    from .config import ProviderConfig
    from .providers.base import Provider

EgressMode = Literal["local-only", "allowlist"]


class ApiKey(BaseModel):
    """One API key. The gateway stores only the hash of the key."""

    name: str
    hash: str
    prefix: str = ""
    team: str = "*"
    agent: str = ""
    # Glob patterns of allowed model names, e.g. ["qwen2.5:*", "mock"].
    models: list[str] = ["*"]
    rpm: int | None = None
    daily_tokens: int | None = None
    # Admin keys may download models.
    admin: bool = False

    @classmethod
    def anonymous(cls) -> ApiKey:
        """The key for requests without a key when authentication is off."""
        return cls(name="anonymous", hash="", team="dev")

    @property
    def label(self) -> str:
        """Short, stable label for metrics and logs: team/agent or the key name."""
        if self.agent:
            return f"{self.team}/{self.agent}"
        return self.name

    def allows_model(self, model: str) -> bool:
        # Ollama clients add ":latest" to names without a tag.
        names = {model, model.removesuffix(":latest")}
        return any(
            fnmatch.fnmatchcase(name, pattern)
            for name in names
            for pattern in self.models
        )


@dataclass(frozen=True)
class ModelRoute:
    """Where a requested model name goes."""

    alias: str
    provider_name: str
    provider: ProviderConfig
    upstream_model: str


@dataclass
class ChatResult:
    """A complete answer from a provider."""

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str = "stop"


@dataclass
class StreamEvent:
    """A text delta, or (at the end) the usage of the whole answer."""

    delta: str = ""
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None


@dataclass
class RequestContext:
    """State of one admitted request, from admission to accounting."""

    key: ApiKey
    alias: str
    provider: Provider
    upstream_model: str
    max_tokens: int
    started_at: float
    upstream_started_at: float = 0.0
    upstream_ended_at: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    status: str = "ok"
    first_token_seen: bool = False
    # Seconds from the upstream start to the first token of a stream.
    first_token_seconds: float | None = None
    finished: bool = False
    # The concurrency slot of the provider, when it has a limit.
    slot: SlotLease | None = None
    # Seconds waited for the provider's next start time (rpm pacing).
    paced_s: float = 0.0
    # Seconds that retries after a 429 or 5xx slept inside the upstream call.
    retry_wait_s: float = 0.0

    UPSTREAM_SECONDS_HEADER: ClassVar[str] = "X-Upstream-Seconds"

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def mark_upstream_start(self) -> None:
        self.upstream_started_at = time.perf_counter()

    def mark_upstream_end(self) -> None:
        if self.upstream_started_at and not self.upstream_ended_at:
            self.upstream_ended_at = time.perf_counter()

    def record_usage(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens

    def upstream_seconds(self) -> float | None:
        """Time with the provider, without retry waits.

        Pacing, slot and retry waits are queueing: they depend on the load
        of the gateway, not on the model. An evaluation measures the model.
        """
        if not (self.upstream_started_at and self.upstream_ended_at):
            return None
        elapsed = self.upstream_ended_at - self.upstream_started_at
        return max(0.0, elapsed - self.retry_wait_s)

    def timing_headers(self) -> dict[str, str]:
        seconds = self.upstream_seconds()
        if seconds is None:
            return {}
        return {self.UPSTREAM_SECONDS_HEADER: f"{seconds:.4f}"}

    def overhead_seconds(self, ended_at: float) -> float | None:
        """Time spent in the gateway outside the upstream call."""
        if not self.upstream_started_at:
            return None
        upstream_ended_at = self.upstream_ended_at or ended_at
        # Waiting for a provider slot or start time is queueing, not gateway work.
        waited = (self.slot.waited_s if self.slot else 0.0) + self.paced_s
        before = self.upstream_started_at - self.started_at - waited
        after = max(0.0, ended_at - upstream_ended_at)
        return before + after

    def log_record(self, ended_at: float) -> dict[str, Any]:
        """One log line per request. It has no prompt or answer content."""
        return {
            "key": self.key.label,
            "model": self.alias,
            "provider": self.provider.name,
            "status": self.status,
            "seconds": round(ended_at - self.started_at, 4),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
        }


class ChatMessages:
    """Helpers for OpenAI-format message lists."""

    @staticmethod
    def text_of(content: Any) -> str:
        """Return the text of a message content (a string or a list of parts)."""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            )
        return ""

    @classmethod
    def join_text(cls, messages: list[dict[str, Any]]) -> str:
        return "\n".join(cls.text_of(message.get("content")) for message in messages)

    @classmethod
    def normalize(cls, messages: list[dict[str, Any]]) -> list[dict[str, str]]:
        """Return messages with a role and plain text content only."""
        return [
            {
                "role": message.get("role", "user"),
                "content": cls.text_of(message.get("content")),
            }
            for message in messages
        ]


class AddedProvider(BaseModel):
    """An OpenAI-compatible server that an admin added in the app."""

    base_url: str


class AddedModel(BaseModel):
    """A model name that an admin added in the app."""

    provider: str
    model: str


class GatewayState(BaseModel):
    """Admin changes that outlive a restart. None: not changed."""

    allowlist: list[str] | None = None
    egress_mode: EgressMode | None = None
    ollama_url: str | None = None
    # Provider -> encrypted key.
    keys: dict[str, str] = Field(default_factory=dict)
    providers: dict[str, AddedProvider] = Field(default_factory=dict)
    models: dict[str, AddedModel] = Field(default_factory=dict)


class ProviderStatus(BaseModel):
    """A provider for the admin view. The value of a key is never shown."""

    name: str
    kind: str
    local: bool
    host: str
    key_env: str
    key_set: bool
    # app: entered by an admin; env: from the environment; none: no key.
    key_source: Literal["app", "env", "none"]
    allowed: bool
    # True: an admin added the server; it can be removed.
    added: bool = False


class ModelStatus(BaseModel):
    """A model name with a provider other than the default one."""

    name: str
    provider: str
    model: str
    added: bool


class ProviderReport(BaseModel):
    egress_mode: str
    egress_locked: bool = False
    allowlist: list[str]
    providers: list[ProviderStatus]
    models: list[ModelStatus] = Field(default_factory=list)


class EgressChange(BaseModel):
    """The egress mode and the hosts that the gateway may reach. A field
    that is not in the request does not change."""

    mode: EgressMode | None = None
    allowlist: list[str] | None = Field(default=None, max_length=50)


class ProviderKeyChange(BaseModel):
    """A new key of a provider. The gateway stores it encrypted."""

    key: SecretStr = Field(min_length=8, max_length=500)

    @field_validator("key")
    @classmethod
    def _key_fits_a_header(cls, value: SecretStr) -> SecretStr:
        text = value.get_secret_value().strip()
        if not text or not all("!" <= char <= "~" for char in text):
            raise ValueError("a key has no spaces and only ASCII characters")
        return SecretStr(text)


class ProviderAdd(BaseModel):
    base_url: str = Field(min_length=8, max_length=300)


class ModelAdd(BaseModel):
    provider: str = Field(min_length=1, max_length=64)
    model: str = Field(min_length=1, max_length=200)


class OllamaChange(BaseModel):
    """The address of Ollama. None: the first one of the installation."""

    url: str | None = Field(default=None, max_length=300)


class OllamaServer(BaseModel):
    """An address with an answer from Ollama."""

    url: str
    models: list[str]
    # True: the server runs on the computer of the gateway.
    this_computer: bool


class OllamaReport(BaseModel):
    url: str
    connected: bool
    changed: bool
    found: list[OllamaServer]


class UpstreamModels(BaseModel):
    """The models that a provider offers."""

    provider: str
    models: list[str]
