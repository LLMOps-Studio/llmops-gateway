"""API key store.

A key looks like ``llk_<32 url-safe characters>``. The gateway stores only
the SHA-256 hash and a short prefix (for logs and the admin view). API keys
have high entropy, so a fast hash is correct here; slow password hashes such
as argon2 are for user passwords.

Each key has a scope: a team and, optionally, one agent. The scope labels
every metric and log line, so latency, tokens and 429s are visible per agent
and per team.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from pathlib import Path

import yaml

from .models import ApiKey


class KeyStore:
    PREFIX = "llk_"
    HASH_SCHEME = "sha256:"

    def __init__(self, keys: list[ApiKey]) -> None:
        self._by_hash = {key.hash: key for key in keys}

    def __len__(self) -> int:
        return len(self._by_hash)

    @classmethod
    def from_file(cls, path: str | Path) -> KeyStore:
        """Load keys from a YAML file. A missing file gives an empty store."""
        if not path or not Path(path).exists():
            return cls([])
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls([ApiKey.model_validate(entry) for entry in data.get("keys", [])])

    @classmethod
    def hash_key(cls, raw: str) -> str:
        return cls.HASH_SCHEME + hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @classmethod
    def generate_key(cls) -> str:
        return cls.PREFIX + secrets.token_urlsafe(24)

    def lookup(self, raw: str | None) -> ApiKey | None:
        if not raw:
            return None
        digest = self.hash_key(raw)
        found = self._by_hash.get(digest)
        # compare_digest keeps the comparison time constant.
        if found is not None and hmac.compare_digest(found.hash, digest):
            return found
        return None
