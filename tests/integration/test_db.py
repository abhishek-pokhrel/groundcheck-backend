"""Runs against the real database from DATABASE_URL inside a transaction that is ROLLED BACK.

Run with: pytest -m db
"""

import os
import uuid

import psycopg
import pytest
from dotenv import dotenv_values
from psycopg.rows import dict_row

from app.db import Repository, normalize_url, single_connection

pytestmark = pytest.mark.db


def _url() -> str:
    url = os.environ.get("DATABASE_URL") or dotenv_values(".env").get("DATABASE_URL")
    if not url:
        pytest.skip("DATABASE_URL not set")
    return normalize_url(url)


@pytest.fixture
def conn():
    c = psycopg.connect(_url(), row_factory=dict_row, prepare_threshold=None, connect_timeout=15)
    try:
        yield c
    finally:
        c.rollback()
        c.close()


@pytest.fixture
def users(conn):
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    for u in (a, b):
        conn.execute("insert into auth.users (id) values (%s)", (u,))
    return a, b


@pytest.fixture
def repo(conn):
    return Repository(lambda: single_connection(conn))


def chunk(i: int, text: str = "Some chunk text.") -> dict:
    return {"chunk_index": i, "text": text, "start_char": i * 10, "end_char": i * 10 + 9,
            "page": i + 1, "embedding": [0.5] * 384}


def make_doc(repo, user, name="Policy.pdf", n_chunks=2):
    return repo.create_document(
        user, name=name, source_type="pdf", page_count=n_chunks, content="Hello world. " * 3,
        chunks=[chunk(i) for i in range(n_chunks)],
    )


def make_check(repo, user, document_id=None, answer="You can carry over ten days. Other claim."):
    claims = [
        {"index": i, "text": f"claim {i}", "start_char": i, "end_char": i + 7, "label": lab,
         "confidence": 0.9, "evidence": [{"rank": 1, "chunk_text": "x"}]}
        for i, lab in enumerate(["contradicted", "supported"])
    ]
    return repo.create_check(
        user, document_id=document_id, document_name="Policy.pdf", question="q?", answer=answer,
        grounded_score=50.0, counts={"supported": 1, "contradicted": 1, "not_found": 0},
        settings={"top_k": 3}, latency_ms=1234, claims=claims[::-1],  # inserted out of order
    )


def test_document_roundtrip_and_chunks(repo, users):
    a, _ = users
    doc = make_doc(repo, a)
    assert doc["char_count"] == len("Hello world. " * 3)
    got = repo.get_document(a, str(doc["id"]))
    assert got["name"] == "Policy.pdf" and got["content"].startswith("Hello")
    chunks = repo.get_chunks(a, str(doc["id"]))
    assert [c["chunk_index"] for c in chunks] == [0, 1]
    assert len(chunks[0]["embedding"]) == 384 and chunks[0]["page"] == 1


def test_list_documents_newest_first_without_content(repo, users, conn):
    a, _ = users
    first = make_doc(repo, a, "first")
    conn.execute("update public.documents set created_at = now() - interval '1 day' "
                 "where id = %s", (first["id"],))
    second = make_doc(repo, a, "second")
    items = repo.list_documents(a)
    assert [d["name"] for d in items] == ["second", "first"]
    assert "content" not in items[0] and items[0]["id"] == second["id"]


def test_rename_updates_name_and_timestamp(repo, users):
    a, _ = users
    doc = make_doc(repo, a)
    renamed = repo.rename_document(a, str(doc["id"]), "New name")
    assert renamed["name"] == "New name" and renamed["updated_at"] >= doc["updated_at"]
    assert "content" not in renamed


def test_delete_document_cascades_chunks_and_keeps_check_history(repo, users, conn):
    a, _ = users
    doc = make_doc(repo, a)
    check = make_check(repo, a, str(doc["id"]))
    assert repo.delete_document(a, str(doc["id"])) is True
    assert repo.get_document(a, str(doc["id"])) is None
    n = conn.execute("select count(*) as n from public.document_chunks where document_id = %s",
                     (doc["id"],)).fetchone()["n"]
    assert n == 0
    got, _claims = repo.get_check(a, str(check["id"]))
    assert got["document_id"] is None and got["document_name"] == "Policy.pdf"


def test_users_cannot_see_or_touch_each_others_documents(repo, users):
    a, b = users
    doc = make_doc(repo, a)
    did = str(doc["id"])
    assert repo.get_document(b, did) is None
    assert repo.list_documents(b) == []
    assert repo.get_chunks(b, did) == []
    assert repo.rename_document(b, did, "hacked") is None
    assert repo.delete_document(b, did) is False
    assert repo.get_document(a, did)["name"] == "Policy.pdf"


def test_unknown_document_id_returns_nothing(repo, users):
    a, _ = users
    missing = str(uuid.uuid4())
    assert repo.get_document(a, missing) is None
    assert repo.delete_document(a, missing) is False


def test_check_roundtrip_with_claims_in_order(repo, users):
    a, _ = users
    check = make_check(repo, a)
    got, claims = repo.get_check(a, str(check["id"]))
    assert got["grounded_score"] == 50.0 and got["latency_ms"] == 1234
    assert got["settings"] == {"top_k": 3}
    assert [c["claim_index"] for c in claims] == [0, 1]
    assert claims[0]["label"] == "contradicted" and claims[0]["evidence"][0]["rank"] == 1


def test_check_with_someone_elses_document_is_saved_without_the_link(repo, users):
    a, b = users
    doc = make_doc(repo, a)
    check = make_check(repo, b, str(doc["id"]))
    assert check["document_id"] is None


def test_list_checks_paginates_newest_first_with_preview(repo, users, conn):
    a, _ = users
    ids = []
    for i in range(3):
        c = make_check(repo, a, answer=("x" * 200) if i == 0 else f"answer {i}")
        conn.execute("update public.checks set created_at = now() - make_interval(mins => %s) "
                     "where id = %s", (10 - i, c["id"]))
        ids.append(c["id"])
    items, total = repo.list_checks(a, limit=2, offset=0)
    assert total == 3 and [i["id"] for i in items] == [ids[2], ids[1]]
    rest, _ = repo.list_checks(a, limit=2, offset=2)
    assert [i["id"] for i in rest] == [ids[0]] and len(rest[0]["answer_preview"]) == 160


def test_users_cannot_see_or_delete_each_others_checks(repo, users):
    a, b = users
    check = make_check(repo, a)
    cid = str(check["id"])
    assert repo.get_check(b, cid) is None
    assert repo.list_checks(b, 20, 0) == ([], 0)
    assert repo.delete_check(b, cid) is False
    assert repo.delete_check(a, cid) is True
    assert repo.get_check(a, cid) is None


def test_failed_chunk_insert_rolls_back_the_document(repo, users):
    a, _ = users
    bad = chunk(0)
    bad["embedding"] = "not a vector"
    with pytest.raises(Exception):  # noqa: B017
        repo.create_document(a, name="x", source_type="txt", page_count=None, content="abc",
                             chunks=[bad])
    assert repo.list_documents(a) == []
