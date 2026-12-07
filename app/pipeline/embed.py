import numpy as np


def embed_texts(embedder, texts: list[str]) -> np.ndarray:
    """Normalised embeddings, shape (len(texts), dim)."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)
    return np.asarray(embedder.encode(texts, normalize_embeddings=True, batch_size=32))
