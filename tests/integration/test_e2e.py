"""End to end: real models + real Postgres through the HTTP routes.

Only authentication is faked (the caller is chosen with the X-Test-User header). Everything else is
real: PDF extraction, chunking, MiniLM embeddings, DeBERTa NLI, psycopg and the Supabase database.
It COMMITS rows, so it creates two throwaway auth users and deletes them (cascading to all their
documents, chunks, checks and claims) when it finishes.

Run with: pytest -m e2e -s
"""

import os
import uuid

import psycopg
import pytest
from dotenv import dotenv_values
from fastapi import Header
from fastapi.testclient import TestClient
from psycopg.rows import dict_row

from app.auth import get_current_user
from app.db import normalize_url
from app.main import app
from tests.pdfmaker import make_pdf

pytestmark = pytest.mark.e2e

PAGE_1 = (
    "Vacation policy. Employees may carry over a maximum of five unused vacation days into the "
    "following calendar year. Carried-over days must be taken by March 31 of the following year, "
    "and any carried-over days not used by that date are forfeited."
)
PAGE_2 = (
    "Remote work. Employees may work from home up to two days per week with manager approval. "
    "Equipment is provided by the company. Expense reports must be submitted within 30 days of "
    "the purchase, and receipts are required for any amount over 25 dollars."
)
ANSWER = (
    "You can carry over ten vacation days. Carried-over days must be taken by March 31. "
    "Expense reports must be submitted within 30 days of the purchase."
)


def _url() -> str:
    url = os.environ.get("DATABASE_URL") or dotenv_values(".env").get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    return normalize_url(url)


def _sql(sql: str, params=()):
    with psycopg.connect(_url(), row_factory=dict_row, prepare_threshold=None,
                         connect_timeout=15) as conn:
        cur = conn.execute(sql, params)
        return cur.fetchall() if cur.description else []


def _close(a, b, tol=1e-4) -> bool:
    """Equality that tolerates the float32 rounding of Postgres `real` columns."""
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) <= tol
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b, strict=True))
    return a == b


@pytest.fixture(scope="module")
def users():
    alice, bob = str(uuid.uuid4()), str(uuid.uuid4())
    _sql("insert into auth.users (id) values (%s), (%s)", (alice, bob))
    try:
        yield alice, bob
    finally:
        _sql("delete from auth.users where id in (%s, %s)", (alice, bob))
        left = _sql("select (select count(*) from public.documents where user_id in (%s, %s)) "
                    "+ (select count(*) from public.checks where user_id in (%s, %s)) as n",
                    (alice, bob, alice, bob))
        assert left[0]["n"] == 0


@pytest.fixture(scope="module")
def client(users):
    alice, _ = users

    def fake_user(x_test_user: str = Header(default=alice)) -> str:
        return x_test_user

    app.dependency_overrides[get_current_user] = fake_user
    c = TestClient(app, raise_server_exceptions=False)
    assert c.get("/v1/health").json() == {"status": "ok", "models_loaded": True}  # loads models
    yield c
    app.dependency_overrides.clear()


@pytest.fixture(scope="module")
def doc(client):
    r = client.post("/v1/documents",
                    files={"file": ("Leave policy.pdf", make_pdf([PAGE_1, PAGE_2]))})
    assert r.status_code == 201, r.text
    return r.json()


def test_upload_stored_text_pages_and_chunks(users, doc):
    assert doc["name"] == "Leave policy.pdf" and doc["source_type"] == "pdf"
    assert doc["page_count"] == 2 and "carry over a maximum of five" in doc["content"]
    chunks = _sql("select chunk_index, page, cardinality(embedding) as dims, start_char, end_char "
                  "from public.document_chunks where document_id = %s order by chunk_index",
                  (doc["id"],))
    assert [c["page"] for c in chunks] == [1, 2]  # one chunk per page, never crossing pages
    assert all(c["dims"] == 384 for c in chunks)
    assert all(doc["content"][c["start_char"]:c["end_char"]].strip() for c in chunks)


@pytest.fixture(scope="module")
def check(client, doc):
    r = client.post("/v1/checks", json={"document_id": doc["id"], "answer": ANSWER,
                                        "question": "How many days carry over?"})
    assert r.status_code == 201, r.text
    return r.json()


def test_check_labels_with_real_models(check, doc):
    labels = [c["label"] for c in check["claims"]]
    assert labels == ["contradicted", "supported", "supported"], check["claims"]
    assert round(check["grounded_score"], 1) == 66.7
    assert check["counts"] == {"supported": 2, "contradicted": 1, "not_found": 0}
    assert check["document_id"] == doc["id"] and check["document_name"] == "Leave policy.pdf"
    for c in check["claims"]:
        assert ANSWER[c["start_char"]:c["end_char"]] == c["text"]
        assert len(c["evidence"]) == 2  # top_k=3 but the document has only 2 chunks
        assert [e["rank"] for e in c["evidence"]] == [1, 2]


def test_evidence_points_at_the_right_page(check):
    carry, deadline, expenses = check["claims"]
    assert carry["evidence"][0]["page"] == 1
    assert "five" in carry["evidence"][0]["chunk_text"]
    assert deadline["evidence"][0]["page"] == 1
    assert expenses["evidence"][0]["page"] == 2


def test_saved_check_matches_what_was_returned(client, check):
    fetched = client.get(f"/v1/checks/{check['id']}")
    assert fetched.status_code == 200
    assert _close(fetched.json(), check)  # same data; floats only differ by float32 rounding


def test_history_lists_the_check(client, check):
    page = client.get("/v1/checks?limit=5").json()
    assert page["total"] >= 1
    item = next(i for i in page["items"] if i["id"] == check["id"])
    assert item["document_name"] == "Leave policy.pdf" and item["answer_preview"] == ANSWER[:160]


def test_check_from_pasted_text_needs_no_document(client):
    r = client.post("/v1/checks", json={"document_text": PAGE_1, "answer": ANSWER[:70]})
    assert r.status_code == 201
    body = r.json()
    assert body["document_id"] is None and body["document_name"] == "Pasted text"
    assert body["claims"][0]["label"] == "contradicted"


def test_warm_check_of_300_words_is_under_10_seconds(client, doc):
    """NFR1. Models are warm: the fixtures above already ran checks."""
    filler = [
        "Employees may carry over five unused vacation days.",
        "Carried-over days must be taken by March 31.",
        "Remote work is allowed two days per week with approval.",
        "Receipts are required for any amount over 25 dollars.",
    ]
    answer = " ".join((filler * 9)[:34])  # 34 sentences, about 300 words
    assert 270 <= len(answer.split()) <= 330
    r = client.post("/v1/checks", json={"document_id": doc["id"], "answer": answer})
    assert r.status_code == 201
    print(f"\n300-word check: latency_ms={r.json()['latency_ms']} claims={len(r.json()['claims'])}")
    assert r.json()["latency_ms"] < 10_000


def test_scanned_pdf_is_rejected_and_nothing_is_stored(client, users):
    alice, _ = users
    before = _sql("select count(*) as n from public.documents where user_id = %s", (alice,))
    r = client.post("/v1/documents", files={"file": ("scan.pdf", make_pdf(["", ""]))})
    assert r.status_code == 422 and r.json()["error"]["code"] == "document_unreadable"
    after = _sql("select count(*) as n from public.documents where user_id = %s", (alice,))
    assert before == after


def test_other_user_cannot_see_anything(client, users, doc, check):
    _, bob = users
    h = {"X-Test-User": bob}
    assert client.get(f"/v1/documents/{doc['id']}", headers=h).status_code == 404
    assert client.get(f"/v1/checks/{check['id']}", headers=h).status_code == 404
    assert client.delete(f"/v1/documents/{doc['id']}", headers=h).status_code == 404
    assert client.get("/v1/documents", headers=h).json() == {"items": []}
    assert client.get("/v1/checks", headers=h).json() == {"items": [], "total": 0}
    r = client.post("/v1/checks", json={"document_id": doc["id"], "answer": ANSWER}, headers=h)
    assert r.status_code == 404


def test_rename_then_delete_keeps_history(client, doc, check):
    r = client.patch(f"/v1/documents/{doc['id']}", json={"name": "Leave policy 2026"})
    assert r.status_code == 200 and r.json()["name"] == "Leave policy 2026"
    assert client.delete(f"/v1/documents/{doc['id']}").status_code == 204
    assert _sql("select count(*) as n from public.document_chunks where document_id = %s",
                (doc["id"],))[0]["n"] == 0  # chunks cascade
    kept = client.get(f"/v1/checks/{check['id']}").json()
    assert kept["document_id"] is None and kept["document_name"] == "Leave policy.pdf"
    assert len(kept["claims"]) == 3
    assert client.delete(f"/v1/checks/{check['id']}").status_code == 204


@pytest.mark.xfail(
    reason="Known NLI limitation, tracked for the RAGTruth sweep: with the 80-120 word windows "
    "the small NLI model scores a TRUE paraphrase of a sentence inside a longer, mixed-topic "
    "chunk as neutral (entailment ~0.00; the same sentence alone scores ~0.99).",
    strict=False,
)
def test_known_issue_true_claim_inside_a_long_mixed_chunk(client):
    r = client.post("/v1/checks", json={
        "document_text": PAGE_2,
        "answer": "Employees may work from home up to two days per week.",
    })
    assert r.json()["claims"][0]["label"] == "supported"
