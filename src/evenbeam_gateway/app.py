"""FastAPI application assembly.

``GatewayApp`` connects the parts: the service (admission, upstream calls,
accounting), the three route groups and one error format. Run it with
``uvicorn --factory evenbeam_gateway.app:GatewayApp.create``.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import __version__
from .concurrency import ProviderSlots
from .config import GatewayConfig
from .errors import GatewayError
from .keys import KeyStore
from .limits import RateLimiter
from .metrics import GatewayMetrics
from .pacing import ProviderPacer
from .routes import AdminRoutes, OllamaRoutes, OpenAIRoutes, SystemRoutes
from .service import GatewayService


class GatewayApp:
    TITLE = "Evenbeam Gateway"

    def __init__(
        self,
        config: GatewayConfig | None = None,
        keys: KeyStore | None = None,
        limiter: RateLimiter | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        slots: ProviderSlots | None = None,
        pacer: ProviderPacer | None = None,
    ) -> None:
        config = config or GatewayConfig.load()
        self.service = GatewayService(
            config=config,
            keys=keys if keys is not None else KeyStore.from_file(config.keys_file),
            limiter=limiter or RateLimiter.create(os.getenv("VALKEY_URL")),
            metrics=GatewayMetrics(),
            transport=transport,
            slots=slots or ProviderSlots.create(os.getenv("VALKEY_URL")),
            pacer=pacer or ProviderPacer.create(os.getenv("VALKEY_URL")),
        )

    @classmethod
    def create(cls) -> FastAPI:
        """Factory for uvicorn: configuration from files and environment."""
        return cls().build()

    def build(self) -> FastAPI:
        app = FastAPI(title=self.TITLE, version=__version__, lifespan=self._lifespan)
        app.add_exception_handler(GatewayError, self._gateway_error)
        for routes in (
            SystemRoutes(self.service),
            OpenAIRoutes(self.service),
            OllamaRoutes(self.service),
            AdminRoutes(self.service),
        ):
            app.include_router(routes.router)
        return app

    @asynccontextmanager
    async def _lifespan(self, _: FastAPI) -> AsyncIterator[None]:
        await self.service.start()
        try:
            yield
        finally:
            await self.service.stop()

    @staticmethod
    async def _gateway_error(_: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, GatewayError)
        return JSONResponse(
            status_code=exc.status, content=exc.to_body(), headers=exc.headers
        )
