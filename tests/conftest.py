import pytest
from fastapi import Header
from fastapi.testclient import TestClient

from app.auth import get_current_user
from app.config import Settings, get_settings
from app.db import get_repository
from app.main import app
from app.pipeline import models
from tests.fakes import FakeEmbedder, FakeNLI, FakeRepository

ALICE = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
BOB = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"


@pytest.fixture
def repo() -> FakeRepository:
    return FakeRepository()


@pytest.fixture
def embedder() -> FakeEmbedder:
    return FakeEmbedder()


@pytest.fixture
def nli() -> FakeNLI:
    return FakeNLI()


@pytest.fixture
def api(repo, embedder, nli):
    """TestClient with a fake repo, fake embedder and fake auth.

    The caller is chosen per request with the `X-Test-User` header (defaults to Alice).
    """

    def fake_user(x_test_user: str = Header(default=ALICE)) -> str:
        return x_test_user

    app.dependency_overrides[get_current_user] = fake_user
    app.dependency_overrides[get_repository] = lambda: repo
    app.dependency_overrides[models.get_embedder] = lambda: embedder
    app.dependency_overrides[models.get_nli] = lambda: nli
    app.dependency_overrides[get_settings] = lambda: Settings()
    yield TestClient(app, raise_server_exceptions=False)
    app.dependency_overrides.clear()


@pytest.fixture
def anonymous():
    """TestClient with the REAL auth dependency (no overrides except a harmless repo)."""
    app.dependency_overrides.clear()
    yield TestClient(app, raise_server_exceptions=False)
