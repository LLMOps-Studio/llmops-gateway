# Changelog

## 1.1.0 (not released)

### Added
- Provider keys in the admin API. The gateway stores them encrypted (`GATEWAY_SECRET_FILE`, default `secret.key` next to `GATEWAY_STATE_FILE`) and never returns them.
- Admin API for providers with the API of OpenAI, their models, and the address of Ollama. A change applies to the next request. A server on this computer (vLLM, LM Studio) is local: the egress mode `local-only` allows it.
- `PUT /admin/egress` also changes the mode. `EGRESS_LOCKED=true` keeps the mode of the installation.

### Fixed
- The image owns `/var/lib/evenbeam-gateway`. Before, the gateway could not save a change to a Docker volume.


## 1.0.0 (2026-12-22)

### Changed
- Renamed to Evenbeam: the repository is `evenbeam-gateway` (was `llmops-gateway`), the package is `evenbeam_gateway` and the command is `evenbeam-gateway`. The usage chunk of a streamed answer has `x_evenbeam` (was `x_llmops`). The configuration folder in the image is `/etc/evenbeam-gateway`.
- README: shorter language note.

## 0.1.0 (Stage 1: one person, one agent)

### Added
- `GET /admin/providers` (key status, never the key) and `PUT /admin/egress` (allowlist, kept in `GATEWAY_STATE_FILE`).
- The usage chunk of a streamed answer has `x_llmops: {upstream_s, first_token_s}`.
- `/api/tags` gives the upstream model and provider of an alias.
- Waits for the Retry-After of a rate limit, up to `max_retry_wait_s`.
