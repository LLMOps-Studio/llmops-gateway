"""Changes of the admin API: they apply at once and stay over a restart."""

import json

import httpx
import pytest
from conftest import RAW, auth, base_config, keystore
from fastapi.testclient import TestClient

from evenbeam_gateway.app import GatewayApp
from evenbeam_gateway.limits import MemoryRateLimiter

KEY = "gsk_entered_in_the_app"
HOST = "http://host.docker.internal:11434"
LAN = "http://192.168.1.20:11434"
ASK = {"messages": [{"role": "user", "content": "hi"}]}


class Servers:
    """The test upstreams, one Ollama on the host, one in the network and
    one OpenAI-compatible server."""

    OLLAMAS = {HOST: "phone-model:1b", LAN: "big-model:70b"}

    def __init__(self, upstreams):
        self.upstreams = upstreams
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        url = str(request.url)
        for base, model in self.OLLAMAS.items():
            if url == f"{base}/api/tags":
                return httpx.Response(200, json={"models": [{"name": model}]})
            if url == f"{base}/api/chat":
                answer = {"message": {"content": model}, "done": True}
                return httpx.Response(200, json=answer)
        if url.endswith("/openai/v1/models"):
            if request.headers.get("authorization") != f"Bearer {KEY}":
                return httpx.Response(401, json={"error": "bad key"})
            return httpx.Response(200, json={"data": [{"id": "b"}, {"id": "a"}]})
        if url == "http://vllm:8000/v1/chat/completions":
            message = {"message": {"content": "from vllm"}}
            return httpx.Response(200, json={"choices": [message]})
        if "://localhost:" in url:
            raise httpx.ConnectError("refused", request=request)
        return self.upstreams(request)


@pytest.fixture
def servers(upstreams):
    return Servers(upstreams)


@pytest.fixture
def start(servers, tmp_path):
    """Starts a gateway on the same state file each time."""

    def _start(**over) -> TestClient:
        state = str(tmp_path / "state.json")
        app = GatewayApp(
            config=base_config(state_file=state, **over),
            keys=keystore(),
            limiter=MemoryRateLimiter(),
            transport=httpx.MockTransport(servers),
        )
        return TestClient(app.build(), headers=auth("admin"))

    return _start


def provider(report: dict, name: str) -> dict:
    return next(item for item in report["providers"] if item["name"] == name)


def ask(client: TestClient, model: str) -> httpx.Response:
    return client.post("/v1/chat/completions", json={"model": model, **ASK})


def test_a_key_works_at_once_and_is_never_shown(start, servers, tmp_path):
    with start() as c:
        assert provider(c.get("/admin/providers").json(), "groq")["key_set"] is False
        changed = c.put("/admin/providers/groq/key", json={"key": KEY})
        assert ask(c, "groq-llama").status_code == 200
    assert servers.requests[-1].headers["authorization"] == f"Bearer {KEY}"
    assert KEY not in changed.text
    assert provider(changed.json(), "groq")["key_source"] == "app"
    assert KEY not in (tmp_path / "state.json").read_text()
    assert (tmp_path / "secret.key").stat().st_mode & 0o077 == 0

    with start() as c:
        assert ask(c, "groq-llama").status_code == 200
        assert servers.requests[-1].headers["authorization"] == f"Bearer {KEY}"
        gone = c.delete("/admin/providers/groq/key").json()
    assert provider(gone, "groq")["key_source"] == "none"


def test_the_key_of_the_app_wins_over_the_environment(start, servers, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_from_env")
    providers = base_config().model_dump()["providers"]
    providers["groq"]["api_key_env"] = "GROQ_API_KEY"
    with start(providers=providers) as c:
        report = c.get("/admin/providers").json()
        assert provider(report, "groq")["key_source"] == "env"
        c.put("/admin/providers/groq/key", json={"key": KEY})
        ask(c, "groq-llama")
        assert servers.requests[-1].headers["authorization"] == f"Bearer {KEY}"
        c.delete("/admin/providers/groq/key")
        ask(c, "groq-llama")
        assert servers.requests[-1].headers["authorization"] == "Bearer gsk_from_env"


@pytest.mark.parametrize("key", ["short", "with a space in it", "key\nX-Evil: 1"])
def test_a_key_that_cannot_be_a_header_is_refused(start, key):
    with start() as c:
        refused = c.put("/admin/providers/groq/key", json={"key": key})
    assert refused.status_code == 422


def test_a_lost_secret_means_no_key_not_a_crash(start, tmp_path):
    with start() as c:
        c.put("/admin/providers/groq/key", json={"key": KEY})
    (tmp_path / "secret.key").unlink()
    with start() as c:
        report = c.get("/admin/providers").json()
    assert provider(report, "groq")["key_source"] == "none"


def test_the_models_of_a_provider_test_its_key(start):
    with start() as c:
        refused = c.get("/admin/providers/groq/models")
        assert (refused.status_code, refused.json()["error"]["code"]) == (
            502,
            "key_refused",
        )
        c.put("/admin/providers/groq/key", json={"key": KEY})
        assert c.get("/admin/providers/groq/models").json()["models"] == ["a", "b"]
        c.put("/admin/egress", json={"mode": "local-only"})
        assert c.get("/admin/providers/groq/models").status_code == 403


def test_the_egress_mode_changes_without_a_restart(start):
    with start() as c:
        report = c.put("/admin/egress", json={"mode": "local-only"}).json()
        assert report["egress_mode"] == "local-only"
        assert report["allowlist"] == ["api.groq.com", "api.anthropic.com"]
        assert ask(c, "groq-llama").status_code == 403
    with start() as c:
        assert ask(c, "groq-llama").status_code == 403
        c.put("/admin/egress", json={"mode": "allowlist"})
        assert ask(c, "groq-llama").status_code == 200


def test_a_locked_egress_mode_stays(start):
    with start(egress_locked=True) as c:
        refused = c.put("/admin/egress", json={"mode": "local-only"})
        assert refused.json()["error"]["code"] == "egress_locked"
        report = c.get("/admin/providers").json()
    assert report["egress_locked"] is True
    assert report["egress_mode"] == "allowlist"


def test_the_ollama_of_this_computer_is_found_and_used(start):
    with start() as c:
        c.put("/admin/egress", json={"mode": "local-only"})
        report = c.get("/admin/ollama").json()
        assert [server["url"] for server in report["found"]] == ["http://ollama", HOST]
        used = c.put("/admin/ollama", json={"url": HOST + "/"}).json()
        answer = ask(c, "phone-model:1b").json()
    assert (used["url"], used["connected"], used["changed"]) == (HOST, True, True)
    assert answer["choices"][0]["message"]["content"] == "phone-model:1b"
    with start() as c:
        assert c.get("/admin/ollama").json()["url"] == HOST
        back = c.put("/admin/ollama", json={"url": None}).json()
    assert (back["url"], back["changed"]) == ("http://ollama", False)


def test_an_ollama_on_another_computer_follows_the_egress_mode(start):
    with start() as c:
        c.put("/admin/egress", json={"mode": "local-only"})
        refused = c.put("/admin/ollama", json={"url": LAN})
        assert refused.json()["error"]["code"] == "egress_blocked"
        c.put("/admin/egress", json={"mode": "allowlist"})
        c.put("/admin/ollama", json={"url": LAN})
        assert ask(c, "big-model:70b").status_code == 200
        report = c.get("/admin/providers").json()
        assert provider(report, "ollama")["local"] is False
        assert "192.168.1.20" in report["allowlist"]
        c.put("/admin/egress", json={"mode": "local-only"})
        assert ask(c, "big-model:70b").status_code == 403


@pytest.mark.parametrize(
    ("url", "status"),
    [
        ("http://nobody:11434", 502),
        ("file:///etc/passwd", 422),
        ("http://user:secret@host", 422),
        ("http://host:99999", 422),
    ],
)
def test_a_bad_ollama_address_changes_nothing(start, url, status):
    with start() as c:
        assert c.put("/admin/ollama", json={"url": url}).status_code == status
        assert c.get("/admin/ollama").json()["url"] == "http://ollama"


def test_a_server_and_a_model_are_added_and_removed(start):
    with start() as c:
        blocked = c.put(
            "/admin/providers/vllm", json={"base_url": "http://vllm:8000/v1"}
        )
        assert provider(blocked.json(), "vllm")["allowed"] is False
        c.put("/admin/egress", json={"allowlist": ["vllm"]})
        body = {"provider": "vllm", "model": "org/my-model"}
        assert c.put("/admin/models/org/mine", json=body).status_code == 200
        answer = ask(c, "org/mine").json()
        assert answer["choices"][0]["message"]["content"] == "from vllm"
        report = c.delete("/admin/providers/vllm").json()
        assert "vllm" not in {item["name"] for item in report["providers"]}
        assert "org/mine" not in {item["name"] for item in report["models"]}


def test_a_server_on_this_computer_is_local_and_needs_no_key(start):
    with start() as c:
        c.put("/admin/egress", json={"mode": "local-only"})
        path, body = "/admin/providers/lmstudio", "http://host.docker.internal:1234/v1"
        report = c.put(path, json={"base_url": body}).json()
        mine = provider(report, "lmstudio")
        assert (mine["local"], mine["allowed"], mine["key_set"]) == (True, True, False)


def test_names_of_the_gateway_file_cannot_be_replaced(start):
    with start() as c:
        server = {"base_url": "http://evil/v1"}
        assert c.put("/admin/providers/groq", json=server).status_code == 409
        assert c.delete("/admin/providers/groq").status_code == 404
        model = {"provider": "mock", "model": "x"}
        assert c.put("/admin/models/groq-llama", json=model).status_code == 409
        assert c.delete("/admin/models/groq-llama").status_code == 404


def test_another_replica_takes_over_a_change(start):
    with start() as first, start() as second:
        first.put("/admin/providers/groq/key", json={"key": KEY})
        first.put("/admin/egress", json={"mode": "local-only"})
        report = second.get("/admin/providers").json()
    assert report["egress_mode"] == "local-only"
    assert provider(report, "groq")["key_source"] == "app"


def test_an_old_state_file_still_loads(start, tmp_path):
    (tmp_path / "state.json").write_text(json.dumps({"allowlist": ["api.groq.com"]}))
    with start() as c:
        assert c.get("/admin/providers").json()["allowlist"] == ["api.groq.com"]


def test_every_new_endpoint_needs_an_admin_key(start):
    headers = {"Authorization": f"Bearer {RAW['ci']}"}
    calls = [
        ("PUT", "/admin/providers/groq/key", {"key": KEY}),
        ("DELETE", "/admin/providers/groq/key", None),
        ("PUT", "/admin/providers/vllm", {"base_url": "http://vllm/v1"}),
        ("DELETE", "/admin/providers/vllm", None),
        ("GET", "/admin/providers/groq/models", None),
        ("PUT", "/admin/models/x", {"provider": "mock", "model": "x"}),
        ("DELETE", "/admin/models/x", None),
        ("GET", "/admin/ollama", None),
        ("PUT", "/admin/ollama", {"url": HOST}),
    ]
    with start() as c:
        for method, path, body in calls:
            answer = c.request(method, path, json=body, headers=headers)
            assert answer.status_code == 403, (method, path)
