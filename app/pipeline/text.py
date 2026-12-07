"""Small text helpers shared by the claim splitter and the chunker."""

import nltk
from nltk.tokenize import sent_tokenize


def ensure_punkt() -> None:
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:  # pragma: no cover - only on a machine without the data
        nltk.download("punkt_tab", quiet=True)


def word_count(text: str) -> int:
    return len(text.split())


def sentence_spans(text: str, base: int = 0) -> list[tuple[int, int]]:
    """Sentence (start, end) offsets of `text`, shifted by `base`."""
    ensure_punkt()
    spans: list[tuple[int, int]] = []
    cursor = 0
    for sent in sent_tokenize(text):
        start = text.find(sent, cursor)
        if start == -1:  # tokenizer normalised something; fall back to the cursor
            start = cursor
        end = start + len(sent)
        spans.append((base + start, base + end))
        cursor = end
    return spans
