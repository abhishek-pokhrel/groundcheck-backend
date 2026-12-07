"""Cosine-similarity retrieval over chunk embeddings (plain numpy)."""

import numpy as np


def normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalise rows; all-zero rows stay zero instead of becoming NaN."""
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.where(norms == 0, 1.0, norms)


def top_k(claim_vecs: np.ndarray, chunk_vecs: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (indices, scores), both shaped (n_claims, min(k, n_chunks)), best first.

    Scores are cosine similarity clipped to 0..1 (SPEC `similarity`).
    """
    claims = normalize(np.atleast_2d(claim_vecs))
    chunks = normalize(np.atleast_2d(chunk_vecs))
    if chunks.shape[0] == 0 or claims.shape[0] == 0 or k < 1:
        return np.empty((claims.shape[0], 0), dtype=int), np.empty((claims.shape[0], 0))
    sims = claims @ chunks.T
    k = min(k, chunks.shape[0])
    order = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    scores = np.clip(np.take_along_axis(sims, order, axis=1), 0.0, 1.0)
    return order, scores
