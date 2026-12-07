"""The three systems as pure functions of the cached features.

Each returns, per answer, a list of booleans: is sentence i predicted hallucinated?
"""

from app.pipeline.report import SUPPORT_MAX_RISK, SUPPORTED, label_claim
from app.pipeline.types import Evidence, NLIProbs


def overlap_system(feats: dict, threshold: float) -> list[bool]:
    """Baseline A: low word overlap with every chunk -> hallucinated."""
    return [s["overlap"] < threshold for s in feats["sentences"]]


def embedding_system(feats: dict, threshold: float) -> list[bool]:
    """Baseline B: low cosine similarity to every chunk -> hallucinated."""
    return [s["cos_max"] < threshold for s in feats["sentences"]]


def groundcheck_system(
    feats: dict,
    top_k: int,
    entail: float,
    contra: float = 0.7,
    max_risk: float = SUPPORT_MAX_RISK,
    word_rules: bool = True,
) -> list[bool]:
    """GroundCheck: contradicted or not_found (anything but supported) -> hallucinated.

    Calls the app's own `label_claim` with the real claim and passage text, so the evaluation
    cannot drift from production. `word_rules=False` withholds the claim text, which leaves only
    the NLI rules (before/after comparison).
    """
    preds = []
    for s in feats["sentences"]:
        evidence = [
            Evidence(
                rank=r,
                chunk_text=e["text"],
                page=None,
                start_char=0,
                end_char=0,
                similarity=e["sim"],
                nli=NLIProbs(e["e"], e["n"], e["c"]),
            )
            for r, e in enumerate(s["ev"][:top_k], start=1)
        ]
        label, _ = label_claim(
            evidence,
            entail,
            contra,
            claim_text=s["text"] if word_rules else None,
            imperative=False if not word_rules else None,
            max_risk=max_risk,
        )
        preds.append(label != SUPPORTED)
    return preds


def entailment_only_system(feats: dict, top_k: int, threshold: float) -> list[bool]:
    """Extra variant: hallucinated when the best entailment over the top-k chunks is below the
    threshold. Contradiction is ignored: on RAGTruth the 3-label rule flagged too many truthful
    sentences as contradicted. Not the production labelling rule."""
    return [
        max((e["e"] for e in s["ev"][:top_k]), default=0.0) < threshold for s in feats["sentences"]
    ]
