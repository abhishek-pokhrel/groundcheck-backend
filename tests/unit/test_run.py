import numpy as np

from app.pipeline.chunking import chunk_pages
from app.pipeline.run import check
from app.pipeline.types import Chunk, Page

VOCAB = ["five", "ten", "days", "march", "remote", "expense", "carry", "forfeited"]


class FakeEmbedder:
    """Bag-of-words vectors over a tiny vocabulary, so similarity is predictable."""

    def __init__(self):
        self.encoded: list[str] = []

    def encode(self, texts, normalize_embeddings, batch_size):
        self.encoded += list(texts)
        return np.array([[float(w in t.lower()) + 0.01 for w in VOCAB] for t in texts])


class FakeNLI:
    """Contradiction if the claim says 'ten' and the passage says 'five'; entailment if both
    share the same number word; otherwise neutral."""

    def __init__(self):
        self.pairs = []

    def predict(self, pairs):
        self.pairs += list(pairs)
        out = []
        for premise, hypothesis in pairs:
            p, h = premise.lower(), hypothesis.lower()
            if "five" in p and "ten" in h:
                out.append([0.02, 0.04, 0.94])
            elif "march" in p and "march" in h:
                out.append([0.91, 0.07, 0.02])
            else:
                out.append([0.1, 0.8, 0.1])
        return np.array(out)


def chunks_for(*texts: str) -> list[Chunk]:
    pos, chunks = 0, []
    for i, t in enumerate(texts):
        chunks.append(Chunk(i, t, pos, pos + len(t), i + 1))
        pos += len(t) + 2
    return chunks


CHUNKS = chunks_for(
    "Employees carry over five days into next year.",
    "Carried-over days are forfeited after March.",
    "Remote work is allowed two days a week.",
    "Expense reports are due in thirty days.",
)
ANSWER = (
    "You can carry over ten days. Carried-over days are forfeited after March. "
    "Part-time staff keep the same allowance."
)


def test_end_to_end_labels_scores_and_evidence():
    report = check(ANSWER, CHUNKS, 3, FakeEmbedder(), FakeNLI())
    labels = [r.label for r in report.claims]
    assert labels == ["contradicted", "supported", "not_found"]
    assert report.counts == {"supported": 1, "contradicted": 1, "not_found": 1}
    assert round(report.grounded_score, 2) == 33.33
    first = report.claims[0]
    assert first.confidence > 0.9
    assert len(first.evidence) == 3
    assert [e.rank for e in first.evidence] == [1, 2, 3]
    sims = [e.similarity for e in first.evidence]
    assert sims == sorted(sims, reverse=True)
    top = first.evidence[0]
    assert top.chunk_text == CHUNKS[0].text and top.page == 1
    assert (top.start_char, top.end_char) == (CHUNKS[0].start_char, CHUNKS[0].end_char)


def test_claim_offsets_are_into_the_answer():
    report = check(ANSWER, CHUNKS, 1, FakeEmbedder(), FakeNLI())
    for r in report.claims:
        assert ANSWER[r.claim.start_char : r.claim.end_char] == r.claim.text


def test_top_k_is_respected_and_capped():
    one = check(ANSWER, CHUNKS, 1, FakeEmbedder(), FakeNLI())
    many = check(ANSWER, CHUNKS, 9, FakeEmbedder(), FakeNLI())
    assert all(len(r.evidence) == 1 for r in one.claims)
    assert all(len(r.evidence) == 4 for r in many.claims)


def test_nli_called_once_with_all_pairs():
    nli = FakeNLI()
    check(ANSWER, CHUNKS, 3, FakeEmbedder(), nli)
    assert len(nli.pairs) == 3 * 3  # claims x top_k, premise first
    assert nli.pairs[0][0] in {c.text for c in CHUNKS}
    assert nli.pairs[0][1].startswith("You can carry over")


def test_stored_chunk_vectors_are_not_recomputed():
    emb = FakeEmbedder()
    vecs = np.array([[1.0] + [0.0] * 7] * 4)
    check(ANSWER, CHUNKS, 2, emb, FakeNLI(), chunk_vecs=vecs)
    assert len(emb.encoded) == 3  # only the 3 claims were embedded, not the 4 chunks


def test_thresholds_are_passed_through():
    # "ten" against "five": a confident contradiction at the default threshold, not at 0.99.
    normal = check(ANSWER, CHUNKS, 3, FakeEmbedder(), FakeNLI())
    lenient = check(ANSWER, CHUNKS, 3, FakeEmbedder(), FakeNLI(), contra_threshold=0.99)
    assert normal.claims[0].label == "contradicted"
    assert lenient.claims[0].label == "not_found"


def test_no_claims_gives_empty_report():
    report = check("Ok.", CHUNKS, 3, FakeEmbedder(), FakeNLI())
    assert report.claims == [] and report.grounded_score == 0.0


def test_no_chunks_marks_everything_not_found():
    report = check(ANSWER, [], 3, FakeEmbedder(), FakeNLI())
    assert {r.label for r in report.claims} == {"not_found"}
    assert report.grounded_score == 0.0


def test_timings_recorded():
    report = check(ANSWER, CHUNKS, 3, FakeEmbedder(), FakeNLI())
    assert set(report.timings_ms) == {"split", "embed", "retrieve", "nli"}


def test_works_with_real_chunker_output():
    text = "Carry over is five days. Days expire in March."
    chunks = chunk_pages([Page(None, text, 0)])
    report = check("You can carry over ten days.", chunks, 3, FakeEmbedder(), FakeNLI())
    assert report.claims[0].label == "contradicted"
