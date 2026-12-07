from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.errors import AppError, register_error_handlers
from app.main import app
from app.pipeline import models


def test_health_is_public_and_warms_models(monkeypatch):
    calls = []
    monkeypatch.setattr(models, "load_all", lambda: calls.append(1))
    monkeypatch.setattr(models, "models_loaded", lambda: True)
    r = TestClient(app).get("/v1/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "models_loaded": True}
    assert calls == [1]


def test_unknown_route_uses_error_format():
    r = TestClient(app).get("/v1/nope")
    assert r.status_code == 404
    assert r.json() == {"error": {"code": "not_found", "message": "We couldn't find that."}}


def _app_with_routes() -> TestClient:
    a = FastAPI()
    register_error_handlers(a)

    @a.get("/boom")
    def boom():
        raise RuntimeError("secret stack detail")

    @a.get("/app")
    def app_err():
        raise AppError("document_unreadable", "scanned", 422)

    @a.get("/need/{n}")
    def need(n: int):
        return n

    return TestClient(a, raise_server_exceptions=False)


def test_app_error_format():
    r = _app_with_routes().get("/app")
    assert r.status_code == 422
    assert r.json() == {"error": {"code": "document_unreadable", "message": "scanned"}}


def test_internal_error_never_leaks_details():
    r = _app_with_routes().get("/boom")
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"
    assert "secret" not in r.text


def test_validation_error_code():
    r = _app_with_routes().get("/need/abc")
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "validation_error"
