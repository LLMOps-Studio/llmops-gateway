"""Prometheus metrics. Labels use the key label (team/agent), never content."""

from prometheus_client import Counter, Histogram

_LAT_BUCKETS = (0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 13, 21, 34, 60, 120)
_OVH_BUCKETS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25)

REQUEST_SECONDS = Histogram(
    "llm_request_seconds",
    "End-to-end LLM request time seen by the gateway client",
    ["model", "provider", "key", "status"],
    buckets=_LAT_BUCKETS,
)
TTFT_SECONDS = Histogram(
    "llm_ttft_seconds",
    "Time to first streamed token",
    ["model", "provider", "key"],
    buckets=_LAT_BUCKETS,
)
GATEWAY_OVERHEAD_SECONDS = Histogram(
    "gateway_overhead_seconds",
    "Gateway time outside the upstream call (auth, limits, mapping)",
    ["provider"],
    buckets=_OVH_BUCKETS,
)
TOKENS_TOTAL = Counter(
    "llm_tokens_total",
    "Tokens reported by the upstream",
    ["model", "key", "direction"],
)
REJECTED_TOTAL = Counter(
    "gateway_rejected_total",
    "Requests rejected by the gateway",
    ["key", "reason"],
)
