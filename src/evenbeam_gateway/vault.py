"""Encryption of the provider keys that an admin enters in the app."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken

logger = logging.getLogger(__name__)


class KeyVault:
    """Encrypts with a key that is in a file of its own.

    The state file alone, for example in a backup, does not show a provider
    key. A person who can read both files can read the keys.
    """

    def __init__(self, path: str) -> None:
        self.path = Path(path) if path else None
        self._fernet: Fernet | None = None

    def encrypt(self, value: str) -> str:
        return self._cipher().encrypt(value.encode("utf-8")).decode("ascii")

    def decrypt(self, token: str) -> str | None:
        """The value, or None when this vault did not encrypt it."""
        try:
            return self._cipher().decrypt(token.encode("ascii")).decode("utf-8")
        except InvalidToken:
            logger.warning("A stored provider key cannot be read. Enter it again.")
            return None

    def _cipher(self) -> Fernet:
        if self._fernet is None:
            self._fernet = Fernet(self._secret())
        return self._fernet

    def _secret(self) -> bytes:
        if self.path is None:
            return Fernet.generate_key()
        try:
            return self.path.read_bytes().strip()
        except FileNotFoundError:
            pass
        self.path.parent.mkdir(parents=True, exist_ok=True)
        secret = Fernet.generate_key()
        try:
            handle = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            # Another replica made it at the same time.
            return self.path.read_bytes().strip()
        with os.fdopen(handle, "wb") as file:
            file.write(secret)
        return secret
