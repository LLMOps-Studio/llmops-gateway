import asyncio
from functools import partial

import fakeredis
import httpx
from conftest import RAW, FakeUpstreams, base_config, keystore
from fastapi.testclient import TestClient

from evenbeam_gateway.app import GatewayApp
from evenbeam_gateway.config import ProviderConfig
from evenbeam_gateway.limits import MemoryRateLimiter
from evenbeam_gateway.pacing import MemoryPacer, ProviderPacer, ValkeyPacer
from evenbeam_gateway.providers.retry import RateLimitRetry, RetryWaits

CHAT = {"messages": [{"role": "user", "content": "hi"}]}


class TestPacers:
    """Three requests at once get start times 60 / rpm seconds apart."""

    @staticmethod
    async def three_turns(pacers: list[ProviderPacer], rpm: int) -> list[float]:
        turns = [
            pacers[index % len(pacers)].wait_turn("groq", rpm, 5.0)
            for index in range(3)
        ]
        return sorted(await asyncio.gather(*turns))

    def test_memory_pacer_spaces_starts(self):
        delays = asyncio.run(self.three_turns([MemoryPacer()], rpm=600))

        assert delays[0] == 0
        assert abs(delays[1] - 0.1) < 0.02
        assert abs(delays[2] - 0.2) < 0.02

    def test_valkey_pacer_shares_one_schedule(self):
        server = fakeredis.FakeServer()
        replicas = [
            ValkeyPacer(fakeredis.FakeAsyncRedis(server=server)) for _ in range(2)
        ]

        delays = asyncio.run(self.three_turns(replicas, rpm=600))

        assert delays[0] < 0.02
        assert abs(delays[1] - 0.1) < 0.02
        assert abs(delays[2] - 0.2) < 0.02

    def test_too_long_wait_takes_no_turn(self):
        pacer = MemoryPacer()

        first = asyncio.run(pacer.wait_turn("groq", 1, 1.0))
        second = asyncio.run(pacer.wait_turn("groq", 1, 1.0))

        assert first == 0
        assert second is None


class TestUpstreamSeconds:
    @staticmethod
    def client(rpm: int | None = None, queue_timeout_s: float = 30.0) -> TestClient:
        config = base_config()
        config.providers["groq"].rpm = rpm
        config.providers["groq"].queue_timeout_s = queue_timeout_s
        app = GatewayApp(
            config=config,
            keys=keystore(),
            limiter=MemoryRateLimiter(),
            transport=httpx.MockTransport(FakeUpstreams()),
        ).build()
        return TestClient(app)

    @staticmethod
    def post(client: TestClient) -> httpx.Response:
        return client.post(
            "/v1/chat/completions",
            json={**CHAT, "model": "groq-llama"},
            headers={"Authorization": f"Bearer {RAW['ci']}"},
        )

    def test_completion_reports_upstream_seconds(self):
        with self.client() as client:
            response = self.post(client)

        assert response.status_code == 200
        assert float(response.headers["X-Upstream-Seconds"]) >= 0

    def test_rpm_limit_refuses_when_no_turn_is_free(self):
        with self.client(rpm=1, queue_timeout_s=0) as client:
            first = self.post(client)
            second = self.post(client)

        assert first.status_code == 200
        assert second.status_code == 429
        assert second.json()["error"]["code"] == "provider_rate_limit"

    def test_retry_waits_are_counted(self):
        sleep = FakeSleep()
        config = ProviderConfig(
            kind="openai_compat", base_url="http://upstream/v1", max_retries=2
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(TwoRateLimits()))
        request = client.build_request("POST", "http://upstream/v1/chat/completions")

        retry = RateLimitRetry(config, sleep)

        waits = asyncio.run(self.send_counted(retry, client, request))

        assert waits == 4.0

    @staticmethod
    async def send_counted(
        retry: RateLimitRetry, client: httpx.AsyncClient, request: httpx.Request
    ) -> float:
        waits = RetryWaits.start()
        await retry.send(partial(client.send, request))
        return waits.seconds


class FakeSleep:
    async def __call__(self, seconds: float) -> None:
        return None


class TwoRateLimits:
    """Answers 429 with Retry-After 2 twice, then 200."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if self.calls <= 2:
            return httpx.Response(429, headers={"retry-after": "2"})
        return httpx.Response(200, json={"choices": []})
