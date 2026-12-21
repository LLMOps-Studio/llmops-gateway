"""Prometheus metrics. Labels use the key label (team/agent), never content.

Each application has its own registry, so tests and several app instances
in one process do not share or duplicate metrics.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from .models import RequestContext


class GatewayMetrics:
    CONTENT_TYPE = CONTENT_TYPE_LATEST
    LATENCY_BUCKETS = (
        0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 13, 21, 34, 60, 120,
    )  # fmt: skip
    OVERHEAD_BUCKETS = (0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25)

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.request_seconds = Histogram(
            "llm_request_seconds",
            "End-to-end LLM request time seen by the gateway client",
            ["model", "provider", "key", "status"],
            buckets=self.LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.ttft_seconds = Histogram(
            "llm_ttft_seconds",
            "Time to first streamed token",
            ["model", "provider", "key"],
            buckets=self.LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.overhead_seconds = Histogram(
            "gateway_overhead_seconds",
            "Gateway time outside the upstream call (auth, limits, mapping)",
            ["provider"],
            buckets=self.OVERHEAD_BUCKETS,
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "llm_tokens_total",
            "Tokens reported by the upstream",
            ["model", "key", "direction"],
            registry=self.registry,
        )
        self.rejected_total = Counter(
            "gateway_rejected_total",
            "Requests rejected by the gateway",
            ["key", "reason"],
            registry=self.registry,
        )

        self.in_flight = Gauge(
            "gateway_provider_in_flight",
            "Requests that hold a concurrency slot of the provider (this replica)",
            ["provider"],
            registry=self.registry,
        )
        self.queue_wait_seconds = Histogram(
            "gateway_queue_wait_seconds",
            "Time a request waited for a concurrency slot of the provider",
            ["provider"],
            buckets=self.LATENCY_BUCKETS,
            registry=self.registry,
        )

    def record_slot_taken(self, provider: str, waited_s: float) -> None:
        self.in_flight.labels(provider).inc()
        self.queue_wait_seconds.labels(provider).observe(waited_s)

    def record_slot_released(self, provider: str) -> None:
        self.in_flight.labels(provider).dec()

    def record_rejection(self, key_label: str, reason: str) -> None:
        self.rejected_total.labels(key_label, reason).inc()

    def record_first_token(self, context: RequestContext, seconds: float) -> None:
        self.ttft_seconds.labels(
            context.alias, context.provider.name, context.key.label
        ).observe(seconds)

    def record_completion(self, context: RequestContext, ended_at: float) -> None:
        provider = context.provider.name
        key = context.key.label
        self.request_seconds.labels(
            context.alias, provider, key, context.status
        ).observe(ended_at - context.started_at)
        overhead = context.overhead_seconds(ended_at)
        if overhead is not None:
            self.overhead_seconds.labels(provider).observe(overhead)
        self.tokens_total.labels(context.alias, key, "in").inc(context.prompt_tokens)
        self.tokens_total.labels(context.alias, key, "out").inc(
            context.completion_tokens
        )

    def render(self) -> bytes:
        return generate_latest(self.registry)
