"""Admin endpoints: provider status and the egress allowlist. Admin keys only."""

from __future__ import annotations

from fastapi import APIRouter, Request

from ..models import EgressChange, ProviderReport
from ..service import GatewayService


class AdminRoutes:
    def __init__(self, service: GatewayService) -> None:
        self.service = service
        self.router = APIRouter(prefix="/admin", tags=["admin"])
        self.router.add_api_route(
            "/providers", self.providers, methods=["GET"], response_model=ProviderReport
        )
        self.router.add_api_route(
            "/egress", self.set_egress, methods=["PUT"], response_model=ProviderReport
        )

    async def providers(self, request: Request) -> ProviderReport:
        """Providers with key status (never the key) and egress state."""
        self.service.require_admin(self.service.authenticate(request))
        return self.service.provider_report()

    async def set_egress(self, body: EgressChange, request: Request) -> ProviderReport:
        """Replace the allowlist of remote hosts. The egress mode stays: in
        local-only mode no remote provider is reachable."""
        self.service.require_admin(self.service.authenticate(request))
        return self.service.set_allowlist(body.allowlist)
