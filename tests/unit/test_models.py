import numpy as np

from app.pipeline import models
from app.pipeline.embed import embed_texts


class FakeEmbedder:
    def encode(self, texts, normalize_embeddings, batch_size):
        assert normalize_embeddings
        return np.ones((len(texts), 4))


def test_embed_texts_shape_and_empty():
    assert embed_texts(FakeEmbedder(), ["a", "b"]).shape == (2, 4)
    assert embed_texts(FakeEmbedder(), []).shape[0] == 0


def test_models_loaded_flag_reflects_state(monkeypatch):
    monkeypatch.setattr(models, "_loaded", {"embedder": True, "nli": False})
    assert models.models_loaded() is False
    monkeypatch.setattr(models, "_loaded", {"embedder": True, "nli": True})
    assert models.models_loaded() is True
