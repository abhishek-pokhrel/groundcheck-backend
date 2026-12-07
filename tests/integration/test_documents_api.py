import uuid

import pytest

from app import auth
from app.db import get_repository
from app.main import app
from app.pipeline import models
from tests.conftest import ALICE, BOB
from tests.fakes import FakeEmbedder
from tests.pdfmaker import make_pdf

POLICY = (
    "Employees may carry over a maximum of five unused vacation days into the following "
    "calendar year. Carried-over days must be taken by March 31 or they are forfeited. "
    "Part-time employees accrue vacation on a pro-rated basis according to their hours."
)
POLICY_BYTES = POLICY.encode()
BOB_HEADERS = {"X-Test-User": BOB}


def upload(api, name="policy.txt", data=POLICY_BYTES, form=None, headers=None):
    return api.post("/v1/documents", files={"file": (name, data)}, data=form or {},
                    headers=headers)


def error_code(response) -> str:
    return response.json()["error"]["code"]


def test_upload_txt(api, repo):
    r = upload(api)
    assert r.status_code == 201
    body = r.json()
    assert set(body) == {"id", "name", "source_type", "page_count", "char_count", "content",
                         "created_at", "updated_at"}
    assert body["name"] == "policy.txt" and body["source_type"] == "txt"
    assert body["page_count"] is None and body["content"] == POLICY
    assert body["char_count"] == len(POLICY)
    stored = repo.get_chunks(ALICE, body["id"])
    assert stored and stored[0]["page"] is None and len(stored[0]["embedding"]) == 8


def test_upload_pdf_keeps_pages(api, repo):
    r = upload(api, "p.pdf", make_pdf([POLICY, POLICY]))
    assert r.status_code == 201
    assert r.json()["source_type"] == "pdf" and r.json()["page_count"] == 2
    assert {c["page"] for c in repo.get_chunks(ALICE, r.json()["id"])} == {1, 2}


def test_custom_name_is_used_and_cleaned(api):
    assert upload(api, form={"name": "  My   policy "}).json()["name"] == "My policy"


def test_blank_name_falls_back_to_filename(api):
    assert upload(api, form={"name": "   "}).json()["name"] == "policy.txt"


def test_too_long_name_is_a_validation_error(api):
    r = upload(api, form={"name": "x" * 201})
    assert r.status_code == 422 and error_code(r) == "validation_error"


def test_scanned_pdf_gives_clear_error_and_stores_nothing(api, repo):
    r = upload(api, "scan.pdf", make_pdf(["", ""]))
    assert r.status_code == 422 and error_code(r) == "document_unreadable"
    assert "scanned" in r.json()["error"]["message"]
    assert repo.documents == {}


def test_too_many_pages(api):
    r = upload(api, "long.pdf", make_pdf([POLICY] * 21))
    assert r.status_code == 422 and error_code(r) == "document_too_long"


def test_file_too_large(api):
    r = upload(api, data=b"a" * (5 * 1024 * 1024 + 1))
    assert r.status_code == 413 and error_code(r) == "file_too_large"


def test_unsupported_type(api):
    r = upload(api, "notes.docx", b"hello")
    assert r.status_code == 415 and error_code(r) == "unsupported_file_type"


def test_missing_file_is_a_validation_error(api):
    r = api.post("/v1/documents", data={"name": "x"})
    assert r.status_code == 422 and error_code(r) == "validation_error"


def test_list_newest_first_without_content(api):
    upload(api, "first.txt")
    upload(api, "second.txt")
    items = api.get("/v1/documents").json()["items"]
    assert [d["name"] for d in items] == ["second.txt", "first.txt"]
    assert "content" not in items[0]


def test_list_is_empty_for_new_user(api):
    assert api.get("/v1/documents").json() == {"items": []}


def test_get_includes_content(api):
    doc = upload(api).json()
    r = api.get(f"/v1/documents/{doc['id']}")
    assert r.status_code == 200 and r.json()["content"] == POLICY


def test_rename(api):
    doc = upload(api).json()
    r = api.patch(f"/v1/documents/{doc['id']}", json={"name": "  Leave policy 2026 "})
    assert r.status_code == 200
    assert r.json()["name"] == "Leave policy 2026" and "content" not in r.json()
    assert api.get(f"/v1/documents/{doc['id']}").json()["name"] == "Leave policy 2026"


@pytest.mark.parametrize("body", [{"name": ""}, {"name": "   "}, {"name": "x" * 201}, {}])
def test_rename_validation(api, body):
    doc = upload(api).json()
    r = api.patch(f"/v1/documents/{doc['id']}", json=body)
    assert r.status_code == 422 and error_code(r) == "validation_error"


def test_delete(api):
    doc = upload(api).json()
    assert api.delete(f"/v1/documents/{doc['id']}").status_code == 204
    assert api.get(f"/v1/documents/{doc['id']}").status_code == 404
    assert api.delete(f"/v1/documents/{doc['id']}").status_code == 404


def test_unknown_and_malformed_ids_are_404(api):
    for bad in (str(uuid.uuid4()), "not-a-uuid"):
        for call in (api.get, api.delete):
            r = call(f"/v1/documents/{bad}")
            assert r.status_code == 404 and error_code(r) == "not_found"
        r = api.patch(f"/v1/documents/{bad}", json={"name": "x"})
        assert r.status_code == 404


def test_user_isolation(api):
    doc = upload(api).json()  # Alice's
    url = f"/v1/documents/{doc['id']}"
    assert api.get(url, headers=BOB_HEADERS).status_code == 404  # never 403
    assert error_code(api.get(url, headers=BOB_HEADERS)) == "not_found"
    assert api.patch(url, json={"name": "hacked"}, headers=BOB_HEADERS).status_code == 404
    assert api.delete(url, headers=BOB_HEADERS).status_code == 404
    assert api.get("/v1/documents", headers=BOB_HEADERS).json() == {"items": []}
    assert api.get(url).json()["name"] == "policy.txt"  # untouched for Alice


def test_every_route_requires_auth(anonymous):
    fake_id = str(uuid.uuid4())
    calls = [
        anonymous.get("/v1/documents"),
        anonymous.post("/v1/documents", files={"file": ("a.txt", b"x")}),
        anonymous.get(f"/v1/documents/{fake_id}"),
        anonymous.patch(f"/v1/documents/{fake_id}", json={"name": "x"}),
        anonymous.delete(f"/v1/documents/{fake_id}"),
    ]
    assert [c.status_code for c in calls] == [401] * 5
    assert all(error_code(c) == "unauthorized" for c in calls)


def test_health_stays_public(anonymous, monkeypatch):
    monkeypatch.setattr(models, "load_all", lambda: None)
    assert anonymous.get("/v1/health").status_code == 200


def test_embedding_failure_is_a_clean_500(api, repo):
    app.dependency_overrides[models.get_embedder] = lambda: FakeEmbedder(fail=True)
    r = upload(api)
    assert r.status_code == 500 and error_code(r) == "internal_error"
    assert "secret" not in r.text and repo.documents == {}


def test_overrides_are_cleaned_between_tests():
    assert auth.get_current_user not in app.dependency_overrides
    assert get_repository not in app.dependency_overrides
