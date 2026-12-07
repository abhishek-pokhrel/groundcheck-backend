"""Group sentences into overlapping passages (~10-25 words) with offsets and page numbers."""

import re

from app.pipeline.text import sentence_spans, word_count
from app.pipeline.types import Chunk, Page

MIN_WORDS = 10
MAX_WORDS = 25

_WORD = re.compile(r"\S+")


def _split_long(
    text: str, start: int, end: int, max_words: int = MAX_WORDS
) -> list[tuple[int, int]]:
    """Cut a sentence longer than MAX_WORDS into word-aligned pieces."""
    words = list(_WORD.finditer(text, start, end))
    if len(words) <= max_words:
        return [(start, end)]
    pieces = []
    for k in range(0, len(words), max_words):
        group = words[k : k + max_words]
        pieces.append((group[0].start(), group[-1].end()))
    return pieces


def _page_spans(text: str, max_words: int) -> list[tuple[int, int, int]]:
    spans = []
    for s, e in sentence_spans(text):
        for ps, pe in _split_long(text, s, e, max_words):
            spans.append((ps, pe, word_count(text[ps:pe])))
    return spans


def chunk_pages(
    pages: list[Page], min_words: int = MIN_WORDS, max_words: int = MAX_WORDS
) -> list[Chunk]:
    """Chunk within each page. Offsets are into the full document content."""
    chunks: list[Chunk] = []
    for page in pages:
        sents = _page_spans(page.text, max_words)
        n = len(sents)
        i = 0
        while i < n:
            j, words = i, 0
            while j < n and (words < min_words or words + sents[j][2] <= max_words):
                words += sents[j][2]
                j += 1
            start, end = sents[i][0], sents[j - 1][1]
            chunks.append(
                Chunk(
                    index=len(chunks),
                    text=page.text[start:end],
                    start_char=page.start_char + start,
                    end_char=page.start_char + end,
                    page=page.number,
                )
            )
            if j >= n:
                break
            i = j - 1 if j - i > 1 else j  # one-sentence overlap
    return chunks
