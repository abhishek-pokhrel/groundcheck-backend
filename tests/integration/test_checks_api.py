import uuid

import pytest

from app.main import app
from app.pipeline import models
from tests.conftest import BOB
from tests.fakes import FakeEmbedder, FakeNLI

POLICY = (
    "Employees may carry over a maximum of five unused vacation days into the following "
    "calendar year. Carried-over days must be taken by March 31 or they are forfeited."
)
ANSWER = (
    "You can carry over ten days. Carried-over days are forfeited after March. "
    "Part-time staff keep the same allowance."
)
BOB_HEADERS = {"X-Test-User": BOB}


def error_code(r) -> str:
    return r.json()["error"]["code"]


@pytest.fixture
def doc_id(api) -> str:
    r = api.post("/v1/documents", files={"file": ("policy.txt", POLICY.encode())})
    return r.json()["id"]


def check(api, doc_id, **extra):
    body = {"document_id": doc_id, "answer": ANSWER, **extra}
    return api.post("/v1/checks", json=body, headers=extra.pop("headers", None))


def test_create_check_from_stored_document(api, doc_id):
    r = check(api, doc_id, question="How many days carry over?")
    assert r.status_code == 201
    body = r.json()
    assert set(body) == {"id", "document_id", "document_name", "question", "grounded_score",
                         "counts", "created_at", "answer", "claims", "settings", "latency_ms"}
    assert body["document_id"] == doc_id and body["document_name"] == "policy.txt"
    assert body["question"] == "How many days carry over?" and body["answer"] == ANSWER
    assert [c["label"] for c in body["claims"]] == ["contradicted", "supported", "not_found"]
    assert body["counts"] == {"supported": 1, "contradicted": 1, "not_found": 1}
    assert round(body["grounded_score"], 2) == 33.33
    assert body["settings"] == {
        "top_k": 3, "entail_threshold": 0.5, "contra_threshold": 0.7,
        "embed_model": "sentence-transformers/all-MiniLM-L6-v2",
        "nli_model": "cross-encoder/nli-deberta-v3-small",
    }
    assert isinstance(body["latency_ms"], int) and body["latency_ms"] >= 0


def test_claim_offsets_and_evidence_shape(api, doc_id):
    body = check(api, doc_id).json()
    for c in body["claims"]:
        assert ANSWER[c["start_char"] : c["end_char"]] == c["text"]
        assert [e["rank"] for e in c["evidence"]] == list(range(1, len(c["evidence"]) + 1))
        sims = [e["similarity"] for e in c["evidence"]]
        assert sims == sorted(sims, reverse=True)
        ev = c["evidence"][0]
        assert set(ev) == {"rank", "chunk_text", "page", "start_char", "end_char", "similarity",
                           "nli"}
        assert set(ev["nli"]) == {"entailment", "neutral", "contradiction"}
        assert ev["page"] is None  # txt document


def test_stored_embeddings_are_reused(api, doc_id, embedder):
    embedder.encoded.clear()
    check(api, doc_id)
    assert len(embedder.encoded) == 3  # the three claims only, not the document chunks


def test_check_from_pasted_text(api, repo, embedder):
    r = api.post("/v1/checks", json={"document_text": POLICY, "answer": ANSWER})
    assert r.status_code == 201
    assert r.json()["document_id"] is None and r.json()["document_name"] == "Pasted text"
    assert repo.documents == {}  # nothing stored as a document
    assert len(embedder.encoded) > 3  # chunks embedded on the fly


def test_top_k_default_custom_and_capped(api, doc_id):
    assert len(check(api, doc_id).json()["claims"][0]["evidence"]) == 2  # fixture has 2 chunks
    r = api.post("/v1/checks", json={"document_text": " ".join([POLICY] * 6), "answer": ANSWER,
                                     "top_k": 1})
    assert r.json()["settings"]["top_k"] == 1
    assert all(len(c["evidence"]) == 1 for c in r.json()["claims"])


@pytest.mark.parametrize("top_k", [0, 6, -1])
def test_top_k_out_of_range(api, doc_id, top_k):
    r = check(api, doc_id, top_k=top_k)
    assert r.status_code == 422 and error_code(r) == "validation_error"


def test_exactly_one_document_source(api, doc_id):
    both = api.post("/v1/checks", json={"document_id": doc_id, "document_text": POLICY,
                                        "answer": ANSWER})
    neither = api.post("/v1/checks", json={"answer": ANSWER})
    blank_text = api.post("/v1/checks", json={"document_text": "  ", "answer": ANSWER})
    for r in (both, neither, blank_text):
        assert r.status_code == 422 and error_code(r) == "validation_error"


@pytest.mark.parametrize("answer", ["", "   \n "])
def test_empty_answer(api, doc_id, answer):
    r = api.post("/v1/checks", json={"document_id": doc_id, "answer": answer})
    assert r.status_code == 422 and error_code(r) == "validation_error"


def test_answer_length_limit_is_600_words(api, doc_id):
    six_hundred = "Days carry. " * 300  # 2 words x 300
    ok = api.post("/v1/checks", json={"document_id": doc_id, "answer": six_hundred})
    assert ok.status_code == 201
    too_long = api.post("/v1/checks", json={"document_id": doc_id,
                                            "answer": six_hundred + "extra"})
    assert too_long.status_code == 422 and error_code(too_long) == "answer_too_long"


def test_pasted_text_too_long(api):
    r = api.post("/v1/checks", json={"document_text": "word " * 20_000, "answer": ANSWER})
    assert r.status_code == 422 and error_code(r) == "document_too_long"


def test_unknown_document_is_404(api):
    r = api.post("/v1/checks", json={"document_id": str(uuid.uuid4()), "answer": ANSWER})
    assert r.status_code == 404 and error_code(r) == "not_found"


def test_someone_elses_document_is_404(api, doc_id):
    r = api.post("/v1/checks", json={"document_id": doc_id, "answer": ANSWER},
                 headers=BOB_HEADERS)
    assert r.status_code == 404 and error_code(r) == "not_found"


def test_answer_without_claims_is_a_valid_empty_check(api, doc_id):
    r = api.post("/v1/checks", json={"document_id": doc_id, "answer": "Ok."})
    assert r.status_code == 201
    assert r.json()["claims"] == [] and r.json()["grounded_score"] == 0
    assert r.json()["counts"] == {"supported": 0, "contradicted": 0, "not_found": 0}


def test_blank_question_is_stored_as_null(api, doc_id):
    assert check(api, doc_id, question="   ").json()["question"] is None


def test_get_returns_the_same_result_as_create(api, doc_id):
    created = check(api, doc_id).json()
    fetched = api.get(f"/v1/checks/{created['id']}")
    assert fetched.status_code == 200
    assert fetched.json() == created


def test_list_paginates_newest_first(api, doc_id):
    ids = [check(api, doc_id).json()["id"] for _ in range(3)]
    page = api.get("/v1/checks?limit=2&offset=0").json()
    assert page["total"] == 3 and [i["id"] for i in page["items"]] == [ids[2], ids[1]]
    rest = api.get("/v1/checks?limit=2&offset=2").json()
    assert [i["id"] for i in rest["items"]] == [ids[0]]
    summary = page["items"][0]
    assert set(summary) == {"id", "document_id", "document_name", "question", "answer_preview",
                            "grounded_score", "counts", "created_at"}


def test_answer_preview_is_160_chars(api, doc_id):
    long_answer = "Carry over days " * 30 + "end."
    api.post("/v1/checks", json={"document_id": doc_id, "answer": long_answer})
    assert len(api.get("/v1/checks").json()["items"][0]["answer_preview"]) == 160


@pytest.mark.parametrize("qs", ["limit=0", "limit=101", "offset=-1", "limit=abc"])
def test_list_validation(api, qs):
    r = api.get(f"/v1/checks?{qs}")
    assert r.status_code == 422 and error_code(r) == "validation_error"


def test_list_empty(api):
    assert api.get("/v1/checks").json() == {"items": [], "total": 0}


def test_delete_check(api, doc_id):
    cid = check(api, doc_id).json()["id"]
    assert api.delete(f"/v1/checks/{cid}").status_code == 204
    assert api.get(f"/v1/checks/{cid}").status_code == 404
    assert api.delete(f"/v1/checks/{cid}").status_code == 404
    assert api.get("/v1/checks").json()["total"] == 0


def test_unknown_and_malformed_check_ids_are_404(api):
    for bad in (str(uuid.uuid4()), "nope"):
        assert api.get(f"/v1/checks/{bad}").status_code == 404
        assert api.delete(f"/v1/checks/{bad}").status_code == 404


def test_history_survives_document_deletion(api, doc_id):
    cid = check(api, doc_id).json()["id"]
    api.delete(f"/v1/documents/{doc_id}")
    body = api.get(f"/v1/checks/{cid}").json()
    assert body["document_id"] is None and body["document_name"] == "policy.txt"
    assert len(body["claims"]) == 3


def test_user_isolation(api, doc_id):
    cid = check(api, doc_id).json()["id"]
    assert api.get(f"/v1/checks/{cid}", headers=BOB_HEADERS).status_code == 404
    assert error_code(api.get(f"/v1/checks/{cid}", headers=BOB_HEADERS)) == "not_found"
    assert api.delete(f"/v1/checks/{cid}", headers=BOB_HEADERS).status_code == 404
    assert api.get("/v1/checks", headers=BOB_HEADERS).json() == {"items": [], "total": 0}
    assert api.get(f"/v1/checks/{cid}").status_code == 200  # still there for Alice


def test_every_route_requires_auth(anonymous):
    cid = str(uuid.uuid4())
    calls = [
        anonymous.post("/v1/checks", json={"document_text": POLICY, "answer": ANSWER}),
        anonymous.get("/v1/checks"),
        anonymous.get(f"/v1/checks/{cid}"),
        anonymous.delete(f"/v1/checks/{cid}"),
    ]
    assert [c.status_code for c in calls] == [401] * 4


@pytest.mark.parametrize("which", ["embedder", "nli"])
def test_model_failure_is_a_clean_500_and_saves_nothing(api, repo, doc_id, which):
    if which == "embedder":
        app.dependency_overrides[models.get_embedder] = lambda: FakeEmbedder(fail=True)
    else:
        app.dependency_overrides[models.get_nli] = lambda: FakeNLI(fail=True)
    r = check(api, doc_id)
    assert r.status_code == 500 and error_code(r) == "internal_error"
    assert "secret" not in r.text and repo.checks == {}
