"""Lazy, cached model loaders. Warm Lambda invocations reuse the loaded models."""

from functools import lru_cache

from app.config import get_settings
from app.pipeline.verifier import NLIVerifier

_loaded = {"embedder": False, "nli": False}


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(get_settings().embed_model)
    _loaded["embedder"] = True
    return model


@lru_cache(maxsize=1)
def get_nli() -> NLIVerifier:
    from sentence_transformers import CrossEncoder

    verifier = NLIVerifier(CrossEncoder(get_settings().nli_model))
    _loaded["nli"] = True
    return verifier


def load_all() -> None:
    get_embedder()
    get_nli()


def models_loaded() -> bool:
    return all(_loaded.values())
