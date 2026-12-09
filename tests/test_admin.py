import json

from conftest import auth, base_config


def test_providers_show_key_status_but_never_the_key(make_client, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_value")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    providers = base_config().model_dump()["providers"]
    providers["groq"]["api_key_env"] = "GROQ_API_KEY"
    providers["anthropic"]["api_key_env"] = "ANTHROPIC_API_KEY"
    with make_client(providers=providers) as c:
        response = c.get("/admin/providers", headers=auth("admin"))

    assert response.status_code == 200
    assert "gsk_secret_value" not in response.text
    report = response.json()
    providers = {item["name"]: item for item in report["providers"]}
    assert providers["groq"]["key_set"] is True
    assert providers["groq"]["host"] == "api.groq.com"
    assert providers["groq"]["allowed"] is True
    assert providers["anthropic"]["key_set"] is False
    assert providers["ollama"]["local"] is True
    assert report["egress_mode"] == "allowlist"


def test_admin_endpoints_need_an_admin_key(make_client):
    with make_client() as c:
        assert c.get("/admin/providers", headers=auth("ci")).status_code == 403
        assert c.get("/admin/providers").status_code == 401
        refused = c.put("/admin/egress", json={"allowlist": []}, headers=auth("ci"))
    assert refused.status_code == 403


def test_allowlist_change_applies_now_and_survives_a_restart(make_client, tmp_path):
    state = tmp_path / "state" / "gateway-state.json"
    with make_client(state_file=str(state)) as c:
        report = c.put(
            "/admin/egress",
            json={"allowlist": ["API.anthropic.com ", "api.anthropic.com"]},
            headers=auth("admin"),
        ).json()
        blocked = c.post(
            "/v1/chat/completions",
            json={
                "model": "groq-llama",
                "messages": [{"role": "user", "content": "hi"}],
            },
            headers=auth("ci"),
        )

    assert report["allowlist"] == ["api.anthropic.com"]
    assert blocked.status_code == 403
    assert json.loads(state.read_text())["allowlist"] == ["api.anthropic.com"]
    with make_client(state_file=str(state)) as c:
        again = c.get("/admin/providers", headers=auth("admin")).json()
    assert again["allowlist"] == ["api.anthropic.com"]
    groq = next(item for item in again["providers"] if item["name"] == "groq")
    assert groq["allowed"] is False
