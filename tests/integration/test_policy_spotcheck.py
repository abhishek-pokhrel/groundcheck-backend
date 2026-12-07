"""Hand-labelled claims on four documents (HR policy, returns policy, contract, security policy).

Claim kinds: paraphrase, quote, changed number, negation, absent, instruction. Run with
`pytest -m model`. Guards the labelling rule and chunk size on policy-style text.
"""

import json
from pathlib import Path

import pytest

from app.config import get_settings
from app.pipeline import models
from app.pipeline.chunking import chunk_pages
from app.pipeline.run import check
from app.pipeline.types import Page

pytestmark = pytest.mark.model

FIXTURES = Path(__file__).parent.parent / "fixtures" / "spotcheck"


def test_spotcheck_accuracy_and_safety():
    settings = get_settings()
    embedder, nli = models.get_embedder(), models.get_nli()
    right = total = 0
    wrongly_supported: list[str] = []
    for labels in sorted(FIXTURES.glob("*.json")):
        chunks = chunk_pages([Page(None, labels.with_suffix(".txt").read_text(), 0)])
        for item in json.loads(labels.read_text()):
            report = check(
                item["claim"],
                chunks,
                settings.top_k,
                embedder,
                nli,
                entail_threshold=settings.entail_threshold,
                contra_threshold=settings.contra_threshold,
            )
            label = report.claims[0].label
            total += 1
            right += label == item["label"]
            if label == "supported" and item["label"] != "supported":
                wrongly_supported.append(item["claim"])
    assert right / total >= 0.9, f"{right}/{total}"
    assert len(wrongly_supported) <= 3, wrongly_supported
