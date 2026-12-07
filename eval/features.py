"""Run the expensive models ONCE per sentence and cache the numbers every system needs.

For each sentence of each answer we store:
  overlap   best word-overlap with any chunk          (baseline A)
  cos_max   best cosine similarity to any chunk       (baseline B)
  ev        NLI probabilities + cosine for the 5 most similar chunks, best first (GroundCheck)
Top-k for k <= 5 is just the first k entries, and the thresholds only change how the numbers are
labelled, so every sweep afterwards is instant.

Per answer we also record seconds spent on each system's own work (not the shared setup).
"""

import json
import time
from collections.abc import Callable
from pathlib import Path

from app.pipeline.chunking import MAX_WORDS, MIN_WORDS, chunk_pages
from app.pipeline.embed import embed_texts
from app.pipeline.lexical import is_imperative, overlap_score, safe_overlap
from app.pipeline.retriever import top_k as retrieve
from app.pipeline.types import Page

MAX_K = 5


def pages_from_passages(passages: list[str]) -> list[Page]:
    pages, offset = [], 0
    for i, text in enumerate(passages, start=1):
        pages.append(Page(number=i, text=text, start_char=offset))
        offset += len(text) + 2
    return pages


def answer_features(
    row: dict, embedder, nli, min_words: int = MIN_WORDS, max_words: int = MAX_WORDS
) -> dict:
    """Features for one prepared answer. `embedder` / `nli` are injected (fakes in tests)."""
    sentences = row["sentences"]
    out = {
        "id": row["id"],
        "sentences": [],
        "n_chunks": 0,
        "t_shared": 0.0,
        "t_overlap": 0.0,
        "t_embed": 0.0,
        "t_nli": 0.0,
    }
    chunks = chunk_pages(pages_from_passages(row["passages"]), min_words, max_words)
    out["n_chunks"] = len(chunks)
    if not sentences:
        return out
    if not chunks:
        out["sentences"] = [
            {
                "text": s["text"],
                "overlap": 0.0,
                "cos_max": 0.0,
                "imp": is_imperative(s["text"]),
                "ev": [],
            }
            for s in sentences
        ]
        return out

    t = time.perf_counter()
    overlaps = [max(overlap_score(s["text"], c.text) for c in chunks) for s in sentences]
    out["t_overlap"] = time.perf_counter() - t

    t = time.perf_counter()
    chunk_vecs = embed_texts(embedder, [c.text for c in chunks])
    claim_vecs = embed_texts(embedder, [s["text"] for s in sentences])
    idx, sims = retrieve(claim_vecs, chunk_vecs, MAX_K)
    out["t_embed"] = time.perf_counter() - t

    t = time.perf_counter()
    pairs = [
        (chunks[int(j)].text, s["text"])
        for s, row_idx in zip(sentences, idx, strict=True)
        for j in row_idx
    ]
    probs = nli.predict(pairs)
    out["t_nli"] = time.perf_counter() - t

    p = 0
    for i in range(len(sentences)):
        ev = []
        for rank, sim in enumerate(sims[i]):
            e, n, c = (float(x) for x in probs[p])
            p += 1
            ev.append(
                {
                    "sim": float(sim),
                    "e": e,
                    "n": n,
                    "c": c,
                    "ov": overlap_score(sentences[i]["text"], chunks[int(idx[i][rank])].text),
                    "os": safe_overlap(sentences[i]["text"], chunks[int(idx[i][rank])].text),
                    "text": chunks[int(idx[i][rank])].text,
                }
            )
        out["sentences"].append(
            {
                "text": sentences[i]["text"],
                "overlap": overlaps[i],
                "cos_max": float(sims[i][0]) if len(sims[i]) else 0.0,
                "imp": is_imperative(sentences[i]["text"]),
                "ev": ev,
            }
        )
    return out


def compute_all(
    rows: list[dict],
    embedder,
    nli,
    cache: Path,
    progress: Callable[[int, int], None] | None = None,
    min_words: int = MIN_WORDS,
    max_words: int = MAX_WORDS,
) -> dict[str, dict]:
    """Features for every row, resuming from (and appending to) the JSONL cache."""
    done: dict[str, dict] = {}
    if cache.exists():
        with cache.open(encoding="utf-8") as f:
            done = {d["id"]: d for d in map(json.loads, filter(str.strip, f))}
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("a", encoding="utf-8") as f:
        for n, row in enumerate(rows, start=1):
            if row["id"] not in done:
                done[row["id"]] = answer_features(row, embedder, nli, min_words, max_words)
                f.write(json.dumps(done[row["id"]]) + "\n")
                f.flush()
            if progress:
                progress(n, len(rows))
    return {row["id"]: done[row["id"]] for row in rows}
