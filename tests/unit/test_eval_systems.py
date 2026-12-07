import numpy as np

from app.pipeline.lexical import content_words, overlap_score
from eval.features import answer_features, compute_all
from eval.metrics import percentile, prf
from eval.run_eval import best, evaluate
from eval.systems import embedding_system, groundcheck_system, overlap_system


class FakeEmbedder:
    """Bag-of-letters vectors: identical text -> cosine 1, unrelated text -> lower."""

    def encode(self, texts, normalize_embeddings=True, batch_size=32):
        vecs = np.zeros((len(texts), 26), dtype=np.float32)
        for i, t in enumerate(texts):
            for ch in t.lower():
                if "a" <= ch <= "z":
                    vecs[i, ord(ch) - 97] += 1
        return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)


class FakeNLI:
    """Entailment if the claim text appears in the premise, else neutral."""

    def predict(self, pairs):
        return np.array(
            [[0.9, 0.08, 0.02] if h.rstrip(".") in p else [0.05, 0.9, 0.05] for p, h in pairs],
            dtype=np.float32,
        )


def make_row(rid="r1", hallucinated=True):
    answer = "The shop opens at nine. It sells moon rocks."
    split = answer.index(" It")
    return {
        "id": rid,
        "hallucinated": hallucinated,
        "passages": ["The shop opens at nine. Closing time is five.", "Parking is free."],
        "sentences": [
            {"index": 0, "text": answer[:split], "start": 0, "end": split, "hallucinated": False},
            {
                "index": 1,
                "text": answer[split + 1 :],
                "start": split + 1,
                "end": len(answer),
                "hallucinated": True,
            },
        ],
    }


def test_content_words_drop_stopwords_and_case():
    assert content_words("The Shop OPENS at nine!") == {"shop", "opens", "nine"}


def test_overlap_score_is_the_share_of_claim_words_found():
    assert overlap_score("shop opens nine", "The shop opens at nine.") == 1.0
    assert overlap_score("shop sells rocks", "The shop opens at nine.") == 1 / 3
    assert overlap_score("the of and", "anything") == 0.0  # nothing but stopwords


def test_prf_known_counts():
    s = prf([True, True, False, False], [True, False, True, False])
    assert (s.precision, s.recall, s.f1, s.support) == (0.5, 0.5, 0.5, 2)
    assert prf([False], [False]).f1 == 0.0  # no positives at all: no division by zero


def test_percentile_nearest_rank():
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95) == 10
    assert percentile([5.0], 95) == 5.0
    assert percentile([], 95) == 0.0


def test_features_find_the_supported_sentence_and_not_the_other():
    feats = answer_features(make_row(), FakeEmbedder(), FakeNLI())
    first, second = feats["sentences"]
    assert first["overlap"] == 1.0 and second["overlap"] < 1.0
    assert first["ev"][0]["e"] > 0.5  # the matching chunk comes first and entails
    assert all(len(s["ev"]) <= 5 for s in feats["sentences"])
    assert feats["t_nli"] >= 0


def test_systems_agree_with_the_labelling_rule():
    feats = answer_features(make_row(), FakeEmbedder(), FakeNLI())
    assert groundcheck_system(feats, top_k=3, entail=0.5) == [False, True]
    # stricter NLI threshold: without the word rules both sentences fail; with them, the verbatim
    # first sentence is still supported by its word overlap
    assert groundcheck_system(feats, top_k=3, entail=0.95, word_rules=False) == [True, True]
    assert groundcheck_system(feats, top_k=3, entail=0.95) == [False, True]
    assert overlap_system(feats, 0.9) == [False, True]
    assert embedding_system(feats, 0.0) == [False, False]  # nothing is below 0


def test_evaluate_scores_sentences_and_answers():
    rows = [make_row("a"), make_row("b", hallucinated=False)]
    feats = {r["id"]: answer_features(r, FakeEmbedder(), FakeNLI()) for r in rows}
    scores = evaluate(rows, feats, lambda f: groundcheck_system(f, 3, 0.5))
    assert scores["sentence"].recall == 1.0 and scores["sentence"].precision == 1.0
    # answer level: both answers contain one flagged sentence, only "a" is truly hallucinated
    assert scores["answer"].precision == 0.5 and scores["answer"].recall == 1.0


def test_best_picks_the_highest_f1_parameter():
    rows = [make_row()]
    feats = {"r1": answer_features(rows[0], FakeEmbedder(), FakeNLI())}
    candidates = {0.5: lambda f: groundcheck_system(f, 3, 0.5), 0.95: lambda f: [True, True]}
    assert best(candidates, rows, feats) == 0.5


def test_compute_all_resumes_from_the_cache(tmp_path):
    rows = [make_row("a"), make_row("b")]
    cache = tmp_path / "f.jsonl"
    compute_all(rows[:1], FakeEmbedder(), FakeNLI(), cache)

    class Boom(FakeNLI):
        def predict(self, pairs):
            raise AssertionError("the cached answer must not be recomputed")

    again = compute_all(rows[:1], FakeEmbedder(), Boom(), cache)  # fully cached: no model call
    assert set(again) == {"a"}
    both = compute_all(rows, FakeEmbedder(), FakeNLI(), cache)
    assert set(both) == {"a", "b"}
    assert len(cache.read_text().splitlines()) == 2
