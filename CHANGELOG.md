# Changelog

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
