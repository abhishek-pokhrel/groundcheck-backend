"""NLI verifier: (premise, hypothesis) pairs -> (entailment, neutral, contradiction) probs."""

from typing import Any

import numpy as np
import torch

BATCH_SIZE = 32
ENTAILMENT, NEUTRAL, CONTRADICTION = 0, 1, 2  # column order of predict() output


def _label_index(id2label: dict[Any, str]) -> list[int]:
    """Model output column for (entailment, neutral, contradiction), read from the config."""
    wanted = ("entail", "neutral", "contradict")
    by_name: dict[str, int] = {}
    for idx, name in id2label.items():
        for key in wanted:
            if key in str(name).lower():
                by_name[key] = int(idx)
    if len(by_name) != 3:
        raise ValueError(f"Unrecognised NLI labels: {dict(id2label)}")
    return [by_name[key] for key in wanted]


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


class NLIVerifier:
    """Wraps a sentence_transformers CrossEncoder (or anything shaped like one)."""

    def __init__(self, model: Any) -> None:
        self._model = model
        self._order = _label_index(model.config.id2label)

    def predict(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        """pairs are (premise, hypothesis). Returns float array (n, 3) summing to 1 per row."""
        if not pairs:
            return np.empty((0, 3), dtype=np.float32)
        with torch.inference_mode():
            logits = self._model.predict(
                [list(p) for p in pairs], batch_size=BATCH_SIZE, apply_softmax=False
            )
        probs = _softmax(np.asarray(logits, dtype=np.float64))
        return probs[:, self._order].astype(np.float32)
