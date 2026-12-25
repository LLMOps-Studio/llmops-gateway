<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo-dark.svg">
    <img alt="Evenbeam" src="https://raw.githubusercontent.com/evenbeam/evenbeam/main/docs/brand/evenbeam-logo.svg" height="48">
  </picture>
</p>

# Evenbeam Gateway

> Part of **[Evenbeam](https://github.com/evenbeam/evenbeam)**: open-source platform to build, evaluate and safely ship LLM agents.

_Formerly LLMOps Studio._

**One controlled entry point for every LLM call: API keys, limits, egress control and p50/p95 metrics per agent.**

> This README uses ASD-STE100 Simplified Technical English.

## Contents

- [Highlights](#highlights)
- [Role in Evenbeam](#role-in-evenbeam)
- [Quick start](#quick-start)
- [API](#api)
- [Configuration](#configuration)
- [Security model](#security-model)
- [Metrics](#metrics)
- [Design decisions](#design-decisions)
- [Tests](#tests)
- [License](#license)

## Highlights

| Area | Function |
|---|---|
| Two API surfaces | OpenAI-compatible `/v1` and Ollama-compatible `/api`. Existing Ollama clients change only `OLLAMA_HOST`. |
| Providers | `ollama`, `openai_compat` (vLLM, Groq, OpenRouter, OpenAI), `anthropic`, `mock`. |
| API keys | SHA-256 hashes only. Each key has a team, an optional agent and a model allowlist. |
| Limits | Sliding-window requests per minute, daily token budget, input size limit, `max_tokens` cap. |
| Provider concurrency | A maximum number of in-flight requests for each provider, shared by all replicas. More requests wait in a queue for a set time. |
| Egress control | `local-only` blocks every provider outside the deployment with HTTP 403. |
| Metrics | Request time, time to first token, tokens and gateway overhead, labelled by `team/agent`. |
| Mock provider | Log-normal latency with a set p50 and p95. CI and load tests need no GPU and no paid API. |

## Role in Evenbeam

```mermaid
flowchart LR
  labs[Labs and agents] -->|OLLAMA_HOST or /v1| gw[evenbeam-gateway]
  ci[CI gate runner] -->|/v1 + key| gw
  gw --> ollama[(Ollama, local)]
  gw --> mock[(Mock, local)]
  gw -. allowlist mode only .-> remote[(Groq / Anthropic)]
  gw --> prom[Prometheus]
```

All LLM calls of the platform go through the gateway. Thus the platform measures latency and tokens at one point, and controls egress at one point.

## Quick start

Prerequisites: Docker, or Python 3.11+.

1. Copy the example configuration:
   ```bash
   cp config/gateway.example.yaml config/gateway.yaml
   ```
2. Create an API key. The command prints the key once and prints a `keys.yaml` entry with the hash:
   ```bash
   pip install -e .
   evenbeam-gateway keygen --name refund-bot --team support --agent refund-bot \
       --models 'qwen2.5:*' mock --rpm 120 --daily-tokens 200000
   ```
3. Put the entry under `keys:` in `config/keys.yaml`.
4. Start the gateway:
   ```bash
   GATEWAY_CONFIG=config/gateway.yaml evenbeam-gateway serve --port 8080
   ```
5. Send a request:
   ```bash
   curl -s localhost:8080/v1/chat/completions \
     -H "Authorization: Bearer $KEY" -H 'content-type: application/json' \
     -d '{"model":"mock","messages":[{"role":"user","content":"ping"}]}'
   ```

With Docker:

```bash
docker build -t evenbeam-gateway .
docker run -p 8080:8080 -v $PWD/config/keys.yaml:/etc/evenbeam-gateway/keys.yaml:ro evenbeam-gateway
```

## API

| Method | Path | Function |
|---|---|---|
| GET | `/health` | Gives status, egress mode and the number of loaded keys. No key is necessary. |
| GET | `/metrics` | Gives Prometheus metrics. |
| GET | `/v1/models` | Lists the models that the key can use. |
| POST | `/v1/chat/completions` | OpenAI chat format. `stream: true` gives server-sent events. With `stream_options.include_usage`, the last chunk has the tokens and `x_evenbeam: {upstream_s, first_token_s}`: the time with the provider and the time to the first token, without the waits for pacing, a slot or retries. |
| GET | `/api/tags` | Ollama model list with digests, filtered by the key. Aliases are added with their upstream model (`model`) and provider (`details.provider`). |
| POST | `/api/chat`, `/api/generate` | Ollama format. Ollama models pass through. Other providers are translated. |
| POST | `/api/embed`, `/api/embeddings` | Ollama embeddings. |
| POST | `/api/show` | Ollama model details. |
| POST | `/api/pull` | Downloads a model. Only admin keys can do this. |
| GET | `/admin/providers` | Admin keys only. Each provider with its host, whether its API key is set (never the key) and whether egress allows it; the egress mode and allowlist. |
| PUT | `/admin/egress` | Admin keys only. Changes the egress mode and the allowlist of remote hosts now. With `GATEWAY_STATE_FILE`, the change stays after a restart and goes before the configuration. `EGRESS_LOCKED=true` refuses a change of the mode. |
| PUT, DELETE | `/admin/providers/{name}/key` | Admin keys only. Stores an API key encrypted, or removes it. No answer contains a key. |
| PUT, DELETE | `/admin/providers/{name}` | Admin keys only. Adds or removes a provider with the API of OpenAI. |
| GET | `/admin/providers/{name}/models` | Admin keys only. The models that the provider offers. |
| PUT, DELETE | `/admin/models/{alias}` | Admin keys only. Adds or removes the alias of a provider model. |
| GET, PUT | `/admin/ollama` | Admin keys only. The Ollama in use and the ones found on this computer; PUT changes the address. |

Send the key as `Authorization: Bearer <key>` or as `X-API-Key: <key>`.

Error responses use one format:

```json
{"error": {"message": "More than 60 requests per minute.", "type": "gateway", "code": "rate_limited"}}
```

| Code | HTTP | Cause |
|---|---|---|
| `invalid_api_key` | 401 | The key is missing or is not known. |
| `model_not_allowed` | 403 | The model is not in the allowlist of the key. |
| `egress_blocked` | 403 | The provider is outside the deployment and the egress mode does not permit it. |
| `model_not_found` | 404 | The model has no alias and there is no default provider. |
| `input_too_large` | 413 | The input is larger than `limits.max_input_tokens`. |
| `rate_limited` | 429 | The key sent more requests than its rpm. The response has `Retry-After`. |
| `token_budget_exceeded` | 429 | The key used all of its daily token budget. |
| `provider_busy` | 429 | The provider had `max_concurrency` requests in flight for all of `queue_timeout_s`. The response has `Retry-After`. |
| `upstream_error` | 502 | The provider gave an error or is not available. |

## Configuration

The gateway reads one YAML file. Refer to [`config/gateway.example.yaml`](config/gateway.example.yaml).

| Environment variable | Function |
|---|---|
| `GATEWAY_CONFIG` | Path of the YAML file. |
| `GATEWAY_KEYS_FILE` | Path of the keys file. |
| `GATEWAY_REQUIRE_AUTH` | `false` accepts requests without a key. Use only for local development. |
| `EGRESS_MODE` | `local-only` or `allowlist`. |
| `EGRESS_ALLOWLIST` | Comma-separated remote hosts for `allowlist` mode. |
| `EGRESS_LOCKED` | `true`: nobody changes the egress mode with the admin API. |
| `GATEWAY_STATE_FILE` | Changes of the admin API. Without it, a change goes away at a restart. |
| `GATEWAY_SECRET_FILE` | The key that encrypts the stored provider keys. Default: `secret.key` next to the state file. |
| `VALKEY_URL` | Shared limits for all replicas. Without it, limits are in memory. |
| `<PROVIDER>_BASE_URL` | Overrides the URL of a provider, for example `OLLAMA_BASE_URL`. |
| `MOCK_SEED` | Makes the mock latency sequence repeatable. |

Model names without an alias go to `default_provider`. Thus any local Ollama model is available without configuration.

### Provider concurrency

Studio workers scale out. A limit in each worker does not protect a provider, because each worker counts only its own calls. All LLM calls go through the gateway, thus the gateway holds the limit:

```yaml
providers:
  ollama:
    kind: ollama
    base_url: http://ollama:11434
    local: true
    max_concurrency: 2    # in-flight requests over all replicas
    queue_timeout_s: 30   # wait time for a free slot, then 429
```

- With `VALKEY_URL`, all replicas share one count. One Lua script removes ended slots, counts and takes a slot. Thus two replicas cannot both take the last slot.
- A slot has an end time (`timeout_s` + 60 s). If a replica stops, its slots become free at that time.
- The gateway releases the slot when the response ends. This also applies to streams and errors.
- Without `max_concurrency`, the provider has no limit.

### Provider rate limits

Free API tiers (for example Groq) limit requests per minute. An evaluation sends many requests in a short time. Set `rpm` to the limit of the provider: the gateway then spaces the requests, so the provider does not refuse them. Hosted providers also answer 500, 502, 503 or 504 for a short time when they are busy. Set `max_retries` to wait and send again after a 429 or 5xx:

```yaml
providers:
  groq:
    kind: openai_compat
    base_url: https://api.groq.com/openai/v1
    api_key_env: GROQ_API_KEY
    rpm: 30                # request starts per minute over all replicas
    queue_timeout_s: 120   # wait time for a start time, then 429
    max_concurrency: 2     # in-flight requests over all replicas
    max_retries: 5         # retries after a 429 or 5xx of the provider
    max_retry_wait_s: 30   # a longer Retry-After stops the retries
```

- With `rpm`, each request takes the next free start time, `60 / rpm` seconds after the previous one. With `VALKEY_URL`, all replicas share one schedule.
- The gateway waits the `Retry-After` value of the provider. Without the header, it waits 1 s, 2 s, 4 s and so on.
- If the provider asks for a longer wait than `max_retry_wait_s`, the caller gets the error at once.
- The default is `max_retries: 0`: the error goes to the caller.

A complete (not streamed) answer has the header `X-Upstream-Seconds`: the time with the provider. It does not include the wait for a start time, a concurrency slot or a retry. An evaluation reads latency from this header, so the load of the gateway does not change the latency of the model.

## Security model

| Layer | Control |
|---|---|
| Authentication | API keys with high entropy. The gateway keeps only the SHA-256 hash and compares in constant time. |
| Authorization | Model allowlist for each key (glob patterns). Admin flag for model downloads. |
| Abuse limits | Requests per minute, daily tokens, input size, output `max_tokens` cap, provider concurrency. |
| Data egress | `local-only` mode blocks remote providers before the gateway opens a connection. |
| Privacy | Metrics and logs record the key label, model and token counts. They do not record prompts or answers. |

## Metrics

| Metric | Type | Labels |
|---|---|---|
| `llm_request_seconds` | histogram | model, provider, key, status |
| `llm_ttft_seconds` | histogram | model, provider, key |
| `gateway_overhead_seconds` | histogram | provider |
| `llm_tokens_total` | counter | model, key, direction |
| `gateway_rejected_total` | counter | key, reason |
| `gateway_provider_in_flight` | gauge | provider |
| `gateway_queue_wait_seconds` | histogram | provider |

Example p95 query for one agent:

```promql
histogram_quantile(0.95, sum by (le) (rate(llm_request_seconds_bucket{key="support/refund-bot"}[5m])))
```

## Design decisions

- **A thin gateway, not a LiteLLM replacement.** The platform must own the measurement point and the egress decision. For many providers in production, put LiteLLM behind this gateway as an `openai_compat` provider.
- **Ollama compatibility.** Labs use LangChain and Ollama clients. The `/api` surface routes them through the gateway with no code change.
- **SHA-256 for API keys.** API keys are random and long. A slow password hash gives no added protection for them.
- **Valkey, not Redis.** Valkey has a BSD licence and speaks the same protocol.

## Tests

```bash
pip install -e ".[dev]"
pytest -q
```

The tests use a fake upstream transport. They need no network, no GPU and no Valkey.

## License

Evenbeam is licensed under the Apache License 2.0. Versions released before 2026-12-21 were published under the MIT License. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
