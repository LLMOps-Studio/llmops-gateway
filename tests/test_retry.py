import asyncio
from functools import partial

import httpx

from evenbeam_gateway.config import ProviderConfig
from evenbeam_gateway.providers.openai_compat import OpenAICompatProvider
from evenbeam_gateway.providers.retry import RateLimitRetry


class FakeSleep:
    """Records the waits instead of sleeping."""

    def __init__(self) -> None:
        self.waits: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


class RateLimitedUpstream:
    """An OpenAI-compatible upstream that answers 429 a given number of times."""

    ANSWER = {
        "choices": [{"message": {"content": "yes"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1},
    }

    def __init__(self, limited: int, retry_after: str | None = "2") -> None:
        self.limited = limited
        self.retry_after = retry_after
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if self.calls <= self.limited:
            headers = {"retry-after": self.retry_after} if self.retry_after else {}
            return httpx.Response(429, headers=headers, text="rate limited")
        return httpx.Response(200, json=self.ANSWER)


class TestRateLimitRetry:
    @staticmethod
    def config(**over) -> ProviderConfig:
        values = {"kind": "openai_compat", "base_url": "http://upstream/v1"}
        values.update(over)
        return ProviderConfig(**values)

    @staticmethod
    def send(retry: RateLimitRetry, upstream: RateLimitedUpstream) -> httpx.Response:
        client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        request = client.build_request("POST", "http://upstream/v1/chat/completions")
        return asyncio.run(retry.send(partial(client.send, request)))

    def test_waits_retry_after_then_succeeds(self):
        sleep = FakeSleep()
        upstream = RateLimitedUpstream(limited=2, retry_after="2")
        retry = RateLimitRetry(self.config(max_retries=3), sleep=sleep)

        response = self.send(retry, upstream)

        assert response.status_code == 200
        assert upstream.calls == 3
        assert sleep.waits == [2.0, 2.0]

    def test_no_retries_by_default(self):
        upstream = RateLimitedUpstream(limited=1)

        response = self.send(RateLimitRetry(self.config(), sleep=FakeSleep()), upstream)

        assert response.status_code == 429
        assert upstream.calls == 1

    def test_long_retry_after_returns_the_429(self):
        sleep = FakeSleep()
        upstream = RateLimitedUpstream(limited=1, retry_after="120")
        config = self.config(max_retries=3, max_retry_wait_s=30)
        retry = RateLimitRetry(config, sleep=sleep)

        response = self.send(retry, upstream)

        assert response.status_code == 429
        assert sleep.waits == []

    def test_backoff_without_header(self):
        sleep = FakeSleep()
        upstream = RateLimitedUpstream(limited=2, retry_after=None)
        retry = RateLimitRetry(self.config(max_retries=2), sleep=sleep)

        response = self.send(retry, upstream)

        assert response.status_code == 200
        assert sleep.waits == [1.0, 2.0]

    def test_provider_chat_retries(self, monkeypatch):
        monkeypatch.setattr(
            "evenbeam_gateway.providers.retry.asyncio.sleep", FakeSleep()
        )
        upstream = RateLimitedUpstream(limited=1, retry_after="0")
        client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        provider = OpenAICompatProvider("groq", self.config(max_retries=1), client)

        result = asyncio.run(
            provider.chat("llama", {"messages": [{"role": "user", "content": "hi"}]})
        )

        assert result.content == "yes"
        assert upstream.calls == 2


class TestTransientServerErrors:
    def test_retries_a_503_then_succeeds(self):
        sleep = FakeSleep()
        upstream = ServerErrorUpstream(failures=1, status=503)
        config = ProviderConfig(
            kind="openai_compat", base_url="http://upstream/v1", max_retries=2
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        request = client.build_request("POST", "http://upstream/v1/chat/completions")

        response = asyncio.run(
            RateLimitRetry(config, sleep=sleep).send(partial(client.send, request))
        )

        assert response.status_code == 200
        assert sleep.waits == [1.0]

    def test_does_not_retry_a_400(self):
        upstream = ServerErrorUpstream(failures=1, status=400)
        config = ProviderConfig(
            kind="openai_compat", base_url="http://upstream/v1", max_retries=2
        )
        client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
        request = client.build_request("POST", "http://upstream/v1/chat/completions")

        retry = RateLimitRetry(config, sleep=FakeSleep())

        response = asyncio.run(retry.send(partial(client.send, request)))

        assert response.status_code == 400
        assert upstream.calls == 1


class ServerErrorUpstream:
    """Answers ``status`` for the first ``failures`` calls, then 200."""

    def __init__(self, failures: int, status: int) -> None:
        self.failures = failures
        self.status = status
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if self.calls <= self.failures:
            return httpx.Response(self.status, text="busy")
        return httpx.Response(200, json=RateLimitedUpstream.ANSWER)
