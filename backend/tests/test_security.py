import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from app.core.config import settings
from app.main import app

LOCAL, REMOTE = ("127.0.0.1", 5000), ("192.168.1.50", 5000)
ORIGIN = "http://localhost:3000"
KEY = "correct-horse"


@pytest.fixture
def call(app_db):
    def _call(path="/api/stream/jobs", client=LOCAL, method="GET", **kwargs):
        return TestClient(app, client=client).request(method, path, **kwargs).status_code

    return _call


def test_without_a_key_only_this_machine_has_access(call, monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", None)
    assert call() == 200
    assert call(client=("::1", 5000)) == 200
    assert call(client=REMOTE) == 403


def test_without_a_key_other_websites_cannot_use_the_browser_as_a_proxy(call, monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", None)
    assert call(headers={"Origin": ORIGIN}) == 200
    assert call(headers={"Origin": "https://evil.example"}) == 403


def test_with_a_key_every_client_needs_it(call, monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", KEY)
    assert call() == 401
    assert call(client=REMOTE, headers={"X-API-Key": "wrong"}) == 401
    assert call(client=REMOTE, headers={"X-API-Key": "wröng".encode()}) == 401
    assert call(client=REMOTE, headers={"X-API-Key": KEY}) == 200
    assert call(f"/api/stream/jobs?api_key={KEY}", client=REMOTE) == 200


def test_every_api_route_is_protected(call, monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", KEY)
    paths = app.openapi()["paths"]
    checked = 0
    for path, methods in paths.items():
        if path.startswith("/api"):
            for method in methods:
                assert call(path.replace("{", "").replace("}", ""), method=method.upper()) == 401, path
                checked += 1
    assert checked >= 20


def test_websocket_uses_the_same_rule(app_db, monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", KEY)
    client = TestClient(app, client=REMOTE)
    with client.websocket_connect(f"/api/ws?api_key={KEY}"):
        pass
    with pytest.raises(WebSocketDisconnect) as denied, client.websocket_connect("/api/ws"):
        pass
    assert denied.value.code == 1008


def test_health_is_public(call, monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", KEY)
    assert call("/health", client=REMOTE) == 200
