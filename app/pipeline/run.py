"""The whole pipeline: answer + document chunks -> Report. Models are injected."""

import logging
import time

import numpy as np

from app.pipeline.claims import split_claims
from app.pipeline.embed import embed_texts
from app.pipeline.report import build_report
from app.pipeline.retriever import top_k as retrieve
from app.pipeline.types import Chunk, Evidence, NLIProbs, Report

log = logging.getLogger(__name__)


def _ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def check(
    answer: str,
    chunks: list[Chunk],
    top_k: int,
    embedder,
    nli,
    *,
    chunk_vecs: np.ndarray | None = None,
    entail_threshold: float = 0.5,
    contra_threshold: float = 0.7,
) -> Report:
    """`chunk_vecs` are stored embeddings (rows match `chunks`); computed on the fly if omitted."""
    timings: dict[str, int] = {}

    t = time.perf_counter()
    claims = split_claims(answer)
    timings["split"] = _ms(t)
    if not claims or not chunks:
        # No claims: nothing to check. No chunks: every claim is simply not found.
        evidence: list[list[Evidence]] = [[] for _ in claims]
        return build_report(claims, evidence, entail_threshold, contra_threshold, timings)

    t = time.perf_counter()
    claim_vecs = embed_texts(embedder, [c.text for c in claims])
    if chunk_vecs is None:
        chunk_vecs = embed_texts(embedder, [c.text for c in chunks])
    timings["embed"] = _ms(t)

    t = time.perf_counter()
    indices, scores = retrieve(claim_vecs, chunk_vecs, top_k)
    timings["retrieve"] = _ms(t)

    t = time.perf_counter()
    pairs = [
        (chunks[j].text, claim.text)
        for claim, row in zip(claims, indices, strict=True)
        for j in row
    ]
    probs = nli.predict(pairs)
    timings["nli"] = _ms(t)

    evidence = []
    p = 0
    for row, row_scores in zip(indices, scores, strict=True):
        items = []
        for rank, (j, sim) in enumerate(zip(row, row_scores, strict=True), start=1):
            e, n, c = (float(x) for x in probs[p])
            p += 1
            ch = chunks[int(j)]
            items.append(
                Evidence(
                    rank,
                    ch.text,
                    ch.page,
                    ch.start_char,
                    ch.end_char,
                    float(sim),
                    NLIProbs(e, n, c),
                )
            )
        evidence.append(items)

    report = build_report(claims, evidence, entail_threshold, contra_threshold, timings)
    log.info("check done: %d claims, timings_ms=%s", len(claims), timings)
    return report
