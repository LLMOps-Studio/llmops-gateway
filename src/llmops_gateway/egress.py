"""Egress control: which providers a request may reach.

- ``local-only``: only providers marked ``local: true`` (inside the
  deployment). Every other provider returns 403. This is the technical
  basis of the claim "evaluation data stays on the host".
- ``allowlist``: local providers, plus remote providers whose base URL host
  is in ``egress.allowlist``.
"""

from __future__ import annotations

from urllib.parse import urlparse

from .config import EgressConfig, ProviderConfig


def egress_allowed(provider: ProviderConfig, egress: EgressConfig) -> bool:
    if provider.local:
        return True
    if egress.mode == "local-only":
        return False
    host = urlparse(provider.base_url).hostname or ""
    return host in egress.allowlist
