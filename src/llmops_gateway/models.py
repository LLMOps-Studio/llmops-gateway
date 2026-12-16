"""Data models shared by the gateway modules."""

from __future__ import annotations

import fnmatch
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from .concurrency import SlotLease
    from .config import ProviderConfig
    from .providers.base import Provider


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


class GatewayState(BaseModel):
    """Admin changes that outlive a restart. None: not changed."""

    allowlist: list[str] | None = None


class ProviderStatus(BaseModel):
    """A provider for the admin view. The value of a key is never shown."""

    name: str
    kind: str
    local: bool
    host: str
    key_env: str
    key_set: bool
    allowed: bool


class ProviderReport(BaseModel):
    egress_mode: str
    allowlist: list[str]
    providers: list[ProviderStatus]


class EgressChange(BaseModel):
    """The hosts of remote providers that the gateway may reach."""

    allowlist: list[str] = Field(max_length=50)
