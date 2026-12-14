# Changelog

## 0.1.0 (Stage 1: one person, one agent)

### Added
- `GET /admin/providers` (key status, never the key) and `PUT /admin/egress` (allowlist, kept in `GATEWAY_STATE_FILE`).
- The usage chunk of a streamed answer has `x_llmops: {upstream_s, first_token_s}`.
- `/api/tags` gives the upstream model and provider of an alias.
- Waits for the Retry-After of a rate limit, up to `max_retry_wait_s`.
