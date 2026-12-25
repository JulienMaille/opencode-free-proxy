"""Model-list contract tests (offline)."""
import asyncio
import sys
from types import SimpleNamespace

_argv = sys.argv
sys.argv = [sys.argv[0]]
import server as srv  # noqa: E402
sys.argv = _argv


def test_v1_models_advertises_served_models_and_aliases(monkeypatch):
    monkeypatch.setattr(srv, "API_KEY", None)
    monkeypatch.setattr(srv, "_models_cache", ["zen-test-free"])
    monkeypatch.setattr(srv, "_models_meta", {})
    monkeypatch.setattr(srv, "_models_checked_at", None)
    monkeypatch.setattr(srv, "_sanitize_models_cache", lambda: None)
    monkeypatch.setattr(srv, "_served_models", lambda: ["zen-test-free"])
    monkeypatch.setattr(srv, "MODEL_ALIASES", {"pickle": "zen-test-free", "gone": "missing-model"})
    req = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={})

    result = asyncio.run(srv.list_models(req))
    ids = {entry["id"] for entry in result["data"]}
    assert "zen-test-free" in ids
    assert "pickle" in ids
    assert "gone" not in ids


def test_metadata_routes_require_auth_for_remote_clients(monkeypatch):
    monkeypatch.setattr(srv, "API_KEY", "secret")
    remote = SimpleNamespace(client=SimpleNamespace(host="192.0.2.5"), headers={})
    local = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={"authorization": "Bearer secret"})
    assert asyncio.run(srv.health(remote)).status_code == 401
    assert asyncio.run(srv.list_models(remote)).status_code == 401
    assert asyncio.run(srv.ollama_tags(remote)).status_code == 401
    assert asyncio.run(srv.ollama_version(remote)).status_code == 401
    assert asyncio.run(srv.ollama_ps(remote)).status_code == 401
    assert asyncio.run(srv.ollama_root(remote)).status_code == 401
    assert asyncio.run(srv.ollama_version(local))["version"]
    assert asyncio.run(srv.health(local))["status"] == "ok"
