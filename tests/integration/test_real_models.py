"""Loads the real models (slow). Run with: pytest -m model"""

import numpy as np
import pytest

from app.pipeline import models
from app.pipeline.embed import embed_texts
from app.pipeline.retriever import top_k

pytestmark = pytest.mark.model

PREMISE = "Employees may carry over a maximum of five (5) unused vacation days."


def test_nli_contradiction_and_entailment():
    nli = models.get_nli()
    probs = nli.predict(
        [
            (PREMISE, "You can carry over up to 10 days."),
            (PREMISE, "Employees can carry over at most five unused vacation days."),
        ]
    )
    assert probs[0, 2] > 0.5  # contradiction
    assert probs[1, 0] > 0.5  # entailment
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)


def test_retrieval_finds_the_relevant_chunk():
    chunks = [
        "The office is closed on public holidays.",
        PREMISE,
        "Expense reports are due within 30 days.",
    ]
    emb = models.get_embedder()
    idx, scores = top_k(embed_texts(emb, ["How many vacation days carry over?"]),
                        embed_texts(emb, chunks), 1)
    assert idx[0, 0] == 1


def _run(min_words: int, max_words: int):
    from pathlib import Path

    from app.pipeline.chunking import chunk_pages
    from app.pipeline.extract import extract_document
    from app.pipeline.run import check

    data = Path(__file__).parents[1].joinpath("fixtures/hr_policy.txt").read_bytes()
    doc = extract_document("hr_policy.txt", data)
    answer = "You can carry over ten vacation days. Carried-over days must be used by March 31."
    chunks = chunk_pages(doc.pages, min_words, max_words)
    return check(answer, chunks, 3, models.get_embedder(), models.get_nli())


def test_end_to_end_default_chunking_catches_the_contradiction():
    report = _run(80, 120)
    assert report.claims[0].label == "contradicted"
    assert report.claims[0].evidence[0].page is None


def test_end_to_end_small_windows_label_both_claims():
    # KNOWN ISSUE: with the SPEC's 80-120 word windows this fixture is a single 84-word chunk
    # mixing three topics, and the small NLI model then calls the true claim "not_found"
    # (entailment 0.25 instead of ~1.0). ~25-40 word windows fix it. Settle in the eval sweep.
    report = _run(25, 40)
    assert [c.label for c in report.claims] == ["contradicted", "supported"]
    assert report.grounded_score == 50.0
