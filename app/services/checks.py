"""Run a check: load or build chunks -> pipeline -> persist -> response."""

import logging
import time
from dataclasses import asdict
from typing import Any

import numpy as np

from app import errors
from app.config import Settings
from app.db import Repository
from app.pipeline.chunking import chunk_pages
from app.pipeline.extract import extract_text
from app.pipeline.run import check as run_pipeline
from app.pipeline.text import word_count
from app.pipeline.types import Chunk
from app.schemas import CheckRequest

log = logging.getLogger(__name__)

MAX_ANSWER_WORDS = 600
PASTED_TEXT_NAME = "Pasted text"


def _stored_chunks(repo: Repository, user_id: str, document_id: str):
    rows = repo.get_chunks(user_id, document_id)
    chunks = [
        Chunk(r["chunk_index"], r["text"], r["start_char"], r["end_char"], r["page"]) for r in rows
    ]
    vectors = np.array([r["embedding"] for r in rows], dtype=np.float32) if rows else None
    return chunks, vectors


def settings_dict(settings: Settings, top_k: int) -> dict[str, Any]:
    return {
        "top_k": top_k,
        "entail_threshold": settings.entail_threshold,
        "contra_threshold": settings.contra_threshold,
        "embed_model": settings.embed_model,
        "nli_model": settings.nli_model,
    }


def run_check(
    repo: Repository, embedder: Any, nli: Any, settings: Settings, user_id: str, req: CheckRequest
) -> dict[str, Any]:
    if word_count(req.answer) > MAX_ANSWER_WORDS:
        raise errors.answer_too_long()
    top_k = req.top_k or settings.top_k
    started = time.perf_counter()

    document_id: str | None = None
    vectors = None
    if req.document_id is not None:
        doc = repo.get_document(user_id, str(req.document_id))
        if doc is None:
            raise errors.not_found("We couldn't find that document.")
        document_id, document_name = str(doc["id"]), doc["name"]
        chunks, vectors = _stored_chunks(repo, user_id, document_id)
    else:
        assert req.document_text is not None
        chunks = chunk_pages(extract_text(req.document_text).pages)
        document_name = PASTED_TEXT_NAME

    report = run_pipeline(
        req.answer,
        chunks,
        top_k,
        embedder,
        nli,
        chunk_vecs=vectors,
        entail_threshold=settings.entail_threshold,
        contra_threshold=settings.contra_threshold,
    )
    latency_ms = int((time.perf_counter() - started) * 1000)

    claims = [
        {
            "index": r.claim.index,
            "text": r.claim.text,
            "start_char": r.claim.start_char,
            "end_char": r.claim.end_char,
            "label": r.label,
            "confidence": r.confidence,
            "evidence": [asdict(e) for e in r.evidence],
        }
        for r in report.claims
    ]
    persist_start = time.perf_counter()
    cfg = settings_dict(settings, top_k)
    check = repo.create_check(
        user_id,
        document_id=document_id,
        document_name=document_name,
        question=req.question,
        answer=req.answer,
        grounded_score=report.grounded_score,
        counts=report.counts,
        settings=cfg,
        latency_ms=latency_ms,
        claims=claims,
    )
    log.info(
        "check %s: %d claims, latency_ms=%d, timings_ms=%s, persist_ms=%d",
        check["id"],
        len(claims),
        latency_ms,
        report.timings_ms,
        int((time.perf_counter() - persist_start) * 1000),
    )
    return to_result(check, [{"claim_index": c["index"], **c} for c in claims])


def to_result(check: dict[str, Any], claims: list[dict[str, Any]]) -> dict[str, Any]:
    """DB rows -> CheckResult-shaped dict."""
    return {
        "id": check["id"],
        "document_id": check["document_id"],
        "document_name": check["document_name"],
        "question": check["question"],
        "grounded_score": check["grounded_score"],
        "counts": {
            "supported": check["supported_count"],
            "contradicted": check["contradicted_count"],
            "not_found": check["not_found_count"],
        },
        "created_at": check["created_at"],
        "answer": check["answer"],
        "claims": [
            {
                "index": c["claim_index"],
                "text": c["text"],
                "start_char": c["start_char"],
                "end_char": c["end_char"],
                "label": c["label"],
                "confidence": c["confidence"],
                "evidence": c["evidence"],
            }
            for c in claims
        ],
        "settings": check["settings"],
        "latency_ms": check["latency_ms"],
    }


def to_summary(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "document_id": row["document_id"],
        "document_name": row["document_name"],
        "question": row["question"],
        "answer_preview": row["answer_preview"],
        "grounded_score": row["grounded_score"],
        "counts": {
            "supported": row["supported_count"],
            "contradicted": row["contradicted_count"],
            "not_found": row["not_found_count"],
        },
        "created_at": row["created_at"],
    }
