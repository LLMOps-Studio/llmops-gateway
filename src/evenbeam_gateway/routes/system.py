"""Health and metrics endpoints. They need no API key."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Response

from ..service import GatewayService


class SystemRoutes:
    def __init__(self, service: GatewayService) -> None:
        self.service = service
        self.router = APIRouter(tags=["system"])
        self.router.add_api_route("/health", self.health, methods=["GET"])
        self.router.add_api_route("/metrics", self.metrics, methods=["GET"])

    async def health(self) -> dict[str, Any]:
        return {
            "status": "healthy",
            "service": "evenbeam-gateway",
            "egress_mode": self.service.egress.mode,
            "providers": sorted(self.service.config.providers),
            "keys_loaded": len(self.service.keys),
        }

    async def metrics(self) -> Response:
        metrics = self.service.metrics
        return Response(metrics.render(), media_type=metrics.CONTENT_TYPE)
