from types import SimpleNamespace

import numpy as np
import pytest

from app.pipeline.verifier import ENTAILMENT, NEUTRAL, NLIVerifier


class FakeCrossEncoder:
    """Mimics CrossEncoder: .config.id2label and .predict() returning raw logits."""

    def __init__(self, id2label, logits):
        self.config = SimpleNamespace(id2label=id2label)
        self._logits = np.asarray(logits, dtype=float)
        self.calls = []

    def predict(self, pairs, batch_size, apply_softmax):
        self.calls.append((len(pairs), batch_size, apply_softmax))
        return self._logits[: len(pairs)]


DEBERTA = {0: "contradiction", 1: "entailment", 2: "neutral"}  # the real model's order


def test_label_order_is_read_from_config_and_reordered():
    # logits in the model's own order: contradiction, entailment, neutral
    fake = FakeCrossEncoder(DEBERTA, [[9.0, 0.0, 0.0]])
    probs = NLIVerifier(fake).predict([("premise", "hypothesis")])
    assert probs[0, 2] > 0.99  # contradiction lands in the last column
    assert probs[0, ENTAILMENT] < 0.01


def test_different_label_order_gives_same_meaning():
    # a model that outputs entailment first
    fake = FakeCrossEncoder({0: "entailment", 1: "neutral", 2: "contradiction"}, [[9.0, 0.0, 0.0]])
    probs = NLIVerifier(fake).predict([("p", "h")])
    assert probs[0, ENTAILMENT] > 0.99


def test_label_names_are_case_insensitive():
    fake = FakeCrossEncoder({0: "NEUTRAL", 1: "Entailment", 2: "CONTRADICTION"}, [[0.0, 9.0, 0.0]])
    assert NLIVerifier(fake).predict([("p", "h")])[0, ENTAILMENT] > 0.99


def test_rows_sum_to_one_and_dtype():
    fake = FakeCrossEncoder(DEBERTA, [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    probs = NLIVerifier(fake).predict([("a", "b"), ("c", "d")])
    assert probs.shape == (2, 3) and probs.dtype == np.float32
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert np.allclose(probs[1], 1 / 3, atol=1e-5)
    # logits 1,2,3 in model order (contradiction, entailment, neutral)
    assert probs[0, NEUTRAL] > probs[0, ENTAILMENT] > probs[0, 2]


def test_single_batched_call_with_raw_logits():
    fake = FakeCrossEncoder(DEBERTA, np.zeros((6, 3)))
    NLIVerifier(fake).predict([("p", "h")] * 6)
    assert fake.calls == [(6, 32, False)]


def test_empty_input_does_not_call_model():
    fake = FakeCrossEncoder(DEBERTA, np.zeros((0, 3)))
    assert NLIVerifier(fake).predict([]).shape == (0, 3)
    assert fake.calls == []


def test_unrecognised_labels_raise():
    with pytest.raises(ValueError):
        NLIVerifier(FakeCrossEncoder({0: "yes", 1: "no", 2: "maybe"}, [[0, 0, 0]]))
