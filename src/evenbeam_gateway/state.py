"""Changes made through the admin API, kept in a JSON file over restarts."""

from __future__ import annotations

import json
import os
from pathlib import Path

from .models import GatewayState


class StateFile:
    """Reads and writes the gateway state file; no file means no changes."""

    def __init__(self, path: str) -> None:
        self.path = Path(path) if path else None
        self._stamp: tuple[int, int] | None = None

    def changed(self) -> bool:
        """True when the file is not the one that was read or written last."""
        stamp = self._now()
        return stamp is not None and stamp != self._stamp

    def _now(self) -> tuple[int, int] | None:
        if self.path is None:
            return None
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        return stat.st_mtime_ns, stat.st_ino

    def load(self) -> GatewayState:
        if self.path is None or not self.path.is_file():
            return GatewayState()
        self._stamp = self._now()
        return GatewayState.model_validate_json(self.path.read_text(encoding="utf-8"))

    def save(self, state: GatewayState) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Write and rename, so a crash never leaves half a file.
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(state.model_dump(), indent=2), encoding="utf-8")
        temporary.chmod(0o600)
        os.replace(temporary, self.path)
        self._stamp = self._now()
