"""Exceptions of the gateway."""

from __future__ import annotations

from typing import Any


class GatewayError(Exception):
    """A request that the gateway refuses or cannot complete.

    The application turns it into one JSON error format for every route.
    """

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.headers = headers or {}

    def to_body(self) -> dict[str, Any]:
        return {
            "error": {"message": self.message, "type": "gateway", "code": self.code}
        }


class UpstreamError(Exception):
    """An error response from a provider."""

    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status
        self.detail = detail
