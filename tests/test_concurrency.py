import asyncio
import time

import fakeredis
import httpx
import pytest
from conftest import RAW, base_config, keystore

from evenbeam_gateway.app import GatewayApp
from evenbeam_gateway.concurrency import MemorySlots, ValkeySlots
from evenbeam_gateway.limits import MemoryRateLimiter

LEASE_S = 60.0


class TestMemorySlots:
    def test_limit_wait_and_release(self):
        async def scenario():
            slots = MemorySlots()
            first = await slots.acquire("ollama", 2, 0.1, LEASE_S)
            second = await slots.acquire("ollama", 2, 0.1, LEASE_S)
            refused = await slots.acquire("ollama", 2, 0.1, LEASE_S)
            assert first and second and refused is None
            assert await slots.in_flight("ollama") == 2
            # Other providers have their own slots.
            assert await slots.acquire("groq", 2, 0.1, LEASE_S) is not None

            waiting = asyncio.create_task(slots.acquire("ollama", 2, 2.0, LEASE_S))
            await asyncio.sleep(0.02)
            started = time.monotonic()
            await slots.release(first)
            lease = await waiting
            # The waiter wakes on the release, not at a later poll.
            assert lease is not None and time.monotonic() - started < 0.05
            assert lease.waited_s > 0

        asyncio.run(scenario())

    def test_lease_of_a_dead_holder_ends(self):
        async def scenario():
            slots = MemorySlots()
            assert await slots.acquire("ollama", 1, 0.0, lease_s=0.05)
            assert await slots.acquire("ollama", 1, 0.0, LEASE_S) is None
            await asyncio.sleep(0.06)
            assert await slots.acquire("ollama", 1, 0.0, LEASE_S) is not None

        asyncio.run(scenario())


class TestValkeySlots:
    def test_replicas_share_one_limit(self):
        async def scenario():
            server = fakeredis.FakeServer()
            replica_a = ValkeySlots(fakeredis.FakeAsyncRedis(server=server))
            replica_b = ValkeySlots(fakeredis.FakeAsyncRedis(server=server))

            lease = await replica_a.acquire("ollama", 2, 0.1, LEASE_S)
            assert await replica_b.acquire("ollama", 2, 0.1, LEASE_S) is not None
            assert await replica_b.acquire("ollama", 2, 0.1, LEASE_S) is None
            assert await replica_a.in_flight("ollama") == 2

            await replica_a.release(lease)
            assert await replica_b.acquire("ollama", 2, 0.1, LEASE_S) is not None

        asyncio.run(scenario())

    def test_expired_leases_are_dropped(self):
        async def scenario():
            slots = ValkeySlots(fakeredis.FakeAsyncRedis())
            assert await slots.acquire("ollama", 1, 0.0, lease_s=0.05)
            await asyncio.sleep(0.08)
            assert await slots.acquire("ollama", 1, 0.0, LEASE_S) is not None

        asyncio.run(scenario())


class SlowMockGateway:
    """A gateway whose mock provider answers in ~0.3 s, one at a time."""

    BODY = {"model": "mock", "messages": [{"role": "user", "content": "hi"}]}

    def __init__(self, queue_timeout_s: float) -> None:
        config = base_config()
        mock = config.providers["mock"]
        mock.latency_ms.p50, mock.latency_ms.p95 = 300, 320
        mock.max_concurrency = 1
        mock.queue_timeout_s = queue_timeout_s
        self.app = GatewayApp(
            config=config, keys=keystore(), limiter=MemoryRateLimiter()
        )

    async def send(self, count: int) -> list[httpx.Response]:
        service = self.app.service
        await service.start()
        transport = httpx.ASGITransport(app=self.app.build())
        headers = {"Authorization": f"Bearer {RAW['ci']}"}
        try:
            async with httpx.AsyncClient(
                transport=transport, base_url="http://gw", headers=headers
            ) as client:
                calls = [
                    client.post("/v1/chat/completions", json=self.BODY)
                    for _ in range(count)
                ]
                return await asyncio.gather(*calls)
        finally:
            await service.stop()


class TestGatewayLimit:
    def test_extra_requests_get_429_with_retry_after(self):
        gateway = SlowMockGateway(queue_timeout_s=0.1)
        responses = asyncio.run(gateway.send(3))

        codes = sorted(response.status_code for response in responses)
        assert codes == [200, 429, 429]
        busy = next(r for r in responses if r.status_code == 429)
        assert busy.json()["error"]["code"] == "provider_busy"
        assert busy.headers["Retry-After"] == "1"
        metrics = gateway.app.service.metrics.render().decode()
        assert 'gateway_provider_in_flight{provider="mock"} 0.0' in metrics

    def test_requests_queue_when_the_wait_is_long_enough(self):
        gateway = SlowMockGateway(queue_timeout_s=5.0)
        started = time.monotonic()
        responses = asyncio.run(gateway.send(3))

        assert [r.status_code for r in responses] == [200, 200, 200]
        # One at a time: about three answer times, not one.
        assert time.monotonic() - started > 0.8

    def test_no_limit_by_default(self):
        assert base_config().providers["ollama"].max_concurrency is None


@pytest.fixture(autouse=True)
def _no_valkey(monkeypatch):
    monkeypatch.delenv("VALKEY_URL", raising=False)
