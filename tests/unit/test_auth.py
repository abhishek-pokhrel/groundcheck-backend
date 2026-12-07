import time
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from app import auth
from app.config import Settings
from app.errors import AppError, register_error_handlers

USER = "11111111-1111-1111-1111-111111111111"
SECRET = "legacy-secret-legacy-secret-legacy-secret"
KEY = ec.generate_private_key(ec.SECP256R1())
OTHER_KEY = ec.generate_private_key(ec.SECP256R1())


class FakeJWKS:
    def get_signing_key_from_jwt(self, token):
        return SimpleNamespace(key=KEY.public_key())


@pytest.fixture(autouse=True)
def fake_jwks(monkeypatch):
    monkeypatch.setattr(auth, "_jwks_client", lambda url: FakeJWKS())


def settings(secret: str = "") -> Settings:
    return Settings(supabase_url="https://x.supabase.co", supabase_jwt_secret=secret)


def token(key=KEY, alg="ES256", **overrides) -> str:
    claims = {"sub": USER, "aud": "authenticated", "exp": int(time.time()) + 3600}
    claims.update(overrides)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, key, algorithm=alg)


def test_valid_es256_token_returns_user_id():
    assert auth.verify_token(token(), settings()) == USER


def test_expired_token_rejected():
    with pytest.raises(AppError) as e:
        auth.verify_token(token(exp=int(time.time()) - 10), settings())
    assert (e.value.code, e.value.status) == ("unauthorized", 401)


def test_wrong_audience_rejected():
    with pytest.raises(AppError):
        auth.verify_token(token(aud="anon"), settings())


def test_missing_audience_rejected():
    with pytest.raises(AppError):
        auth.verify_token(token(aud=None), settings())


def test_missing_sub_rejected():
    with pytest.raises(AppError):
        auth.verify_token(token(sub=None), settings())


def test_missing_exp_rejected():
    with pytest.raises(AppError):
        auth.verify_token(token(exp=None), settings())


def test_token_signed_by_another_key_rejected():
    with pytest.raises(AppError):
        auth.verify_token(token(key=OTHER_KEY), settings())


def test_garbage_token_rejected():
    with pytest.raises(AppError):
        auth.verify_token("not.a.jwt", settings())


def test_alg_none_rejected():
    forged = jwt.encode({"sub": USER, "aud": "authenticated", "exp": 9999999999}, None,
                        algorithm="none")
    with pytest.raises(AppError):
        auth.verify_token(forged, settings(SECRET))


def test_hs256_accepted_only_with_configured_secret():
    t = token(key=SECRET, alg="HS256")
    assert auth.verify_token(t, settings(SECRET)) == USER
    with pytest.raises(AppError):
        auth.verify_token(t, settings(""))


def test_hs256_with_wrong_secret_rejected():
    with pytest.raises(AppError):
        auth.verify_token(token(key="x" * 40, alg="HS256"), settings(SECRET))


def test_jwks_failure_is_a_401_not_a_crash(monkeypatch):
    class Broken:
        def get_signing_key_from_jwt(self, token):
            raise RuntimeError("network down")

    monkeypatch.setattr(auth, "_jwks_client", lambda url: Broken())
    with pytest.raises(AppError) as e:
        auth.verify_token(token(), settings())
    assert e.value.status == 401


def test_missing_supabase_url_rejected():
    with pytest.raises(AppError):
        auth.verify_token(token(), Settings(supabase_url=""))


def _client() -> TestClient:
    app = FastAPI()
    register_error_handlers(app)
    app.dependency_overrides[auth.get_settings] = lambda: settings()

    @app.get("/me")
    def me(user_id: str = Depends(auth.get_current_user)):
        return {"user_id": user_id}

    return TestClient(app)


def test_dependency_accepts_bearer_token():
    r = _client().get("/me", headers={"Authorization": f"Bearer {token()}"})
    assert r.status_code == 200 and r.json() == {"user_id": USER}


def test_dependency_without_header_is_401_in_spec_format():
    r = _client().get("/me")
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"


def test_dependency_with_non_bearer_scheme_is_401():
    r = _client().get("/me", headers={"Authorization": f"Basic {token()}"})
    assert r.status_code == 401


def test_dependency_with_bad_token_is_401():
    r = _client().get("/me", headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401
