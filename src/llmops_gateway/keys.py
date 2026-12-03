"""API keys.

A key looks like ``llk_<32 url-safe characters>``. The gateway stores only
the SHA-256 hash and a short prefix (for logs and the admin view). API keys
have high entropy, so a fast hash is correct here; slow password hashes such
as argon2 are for user passwords (studio-core).

Each key has a scope: a team and, optionally, one agent. The scope labels
every metric and log line, so latency, tokens and 429s are visible per agent
and per team.
"""

from __future__ import annotations

import fnmatch
import hashlib
import hmac
import secrets
from pathlib import Path

import yaml
from pydantic import BaseModel

KEY_PREFIX = "llk_"


class ApiKey(BaseModel):
    name: str
    hash: str
    prefix: str = ""
    team: str = "*"
    agent: str = ""
    # Glob patterns of allowed model names, e.g. ["qwen2.5:*", "mock-*"].
    models: list[str] = ["*"]
    rpm: int | None = None
    daily_tokens: int | None = None
    # Admin keys may call /api/pull (download models).
    admin: bool = False

    def allows_model(self, model: str) -> bool:
        names = {model, model.removesuffix(":latest")}
        return any(fnmatch.fnmatchcase(n, p) for n in names for p in self.models)

    @property
    def label(self) -> str:
        """Short, stable label for metrics: team/agent or the key name."""
        if self.agent:
            return f"{self.team}/{self.agent}"
        return self.name


ANONYMOUS = ApiKey(name="anonymous", hash="", team="dev")


def hash_key(raw: str) -> str:
    return "sha256:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(24)


class KeyStore:
    def __init__(self, keys: list[ApiKey]):
        self._by_hash = {k.hash: k for k in keys}

    @classmethod
    def from_file(cls, path: str | Path) -> KeyStore:
        if not path or not Path(path).exists():
            return cls([])
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls([ApiKey.model_validate(k) for k in data.get("keys", [])])

    def lookup(self, raw: str | None) -> ApiKey | None:
        if not raw:
            return None
        digest = hash_key(raw)
        found = self._by_hash.get(digest)
        # compare_digest keeps the comparison time constant.
        if found is not None and hmac.compare_digest(found.hash, digest):
            return found
        return None

    def __len__(self) -> int:
        return len(self._by_hash)
