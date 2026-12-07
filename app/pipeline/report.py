"""Labelling rule (SPEC section 6), grounded score and Report assembly."""

import math

from app.pipeline.lexical import contains_claim, is_imperative, numbers_covered, safe_overlap
from app.pipeline.types import Claim, ClaimResult, Evidence, Report

SUPPORTED = "supported"
CONTRADICTED = "contradicted"
NOT_FOUND = "not_found"
LABELS = (SUPPORTED, CONTRADICTED, NOT_FOUND)
# SPEC section 6, rule 3: support score from entailment and word overlap with the passages.
# P(unsupported) = sigmoid(INTERCEPT + W_ENTAIL * E + W_OVERLAP * O). Fitted on RAGTruth dev
# (eval/fit_support.py); a claim is supported when P(unsupported) < SUPPORT_MAX_RISK.
SUPPORT_INTERCEPT = -1.124
SUPPORT_W_ENTAIL = -1.257
SUPPORT_W_OVERLAP = -2.175
SUPPORT_MAX_RISK = 0.09

# SPEC section 6, rule 2: a passage can only contradict a claim when it is about the same thing.
CONTRA_MIN_SIMILARITY = 0.4


def support_risk(entailment: float, overlap: float) -> float:
    """P(unsupported) from the best entailment and the best guarded word overlap (rule 3)."""
    z = SUPPORT_INTERCEPT + SUPPORT_W_ENTAIL * entailment + SUPPORT_W_OVERLAP * overlap
    return 1.0 / (1.0 + math.exp(-z))


def label_claim(
    evidence: list[Evidence],
    entail_threshold: float,
    contra_threshold: float,
    *,
    claim_text: str | None = None,
    overlap: float | None = None,
    imperative: bool | None = None,
    verbatim: bool | None = None,
    max_risk: float = SUPPORT_MAX_RISK,
) -> tuple[str, float]:
    """SPEC section 6. E / C are the max entailment / contradiction over the retrieved passages.

    `claim_text` enables the word-level parts (verbatim match, overlap, instruction detection).
    `overlap`, `imperative` and `verbatim` can be passed in when already computed (the evaluation
    caches them). Without any of them, only rules 1, 3 (NLI part) and 5 apply.
    """
    e = max((ev.nli.entailment for ev in evidence), default=0.0)
    c = max(
        (ev.nli.contradiction for ev in evidence if ev.similarity >= CONTRA_MIN_SIMILARITY),
        default=0.0,
    )
    if verbatim is None:
        verbatim = bool(claim_text) and any(
            contains_claim(claim_text, ev.chunk_text) for ev in evidence
        )
    if overlap is None and claim_text:
        overlap = max((safe_overlap(claim_text, ev.chunk_text) for ev in evidence), default=0.0)
    if imperative is None:
        imperative = bool(claim_text) and is_imperative(claim_text)
    if verbatim:
        return SUPPORTED, 1.0
    if evidence and e >= entail_threshold:
        # The most on-topic passage decides: the best-entailing passage supports the claim unless
        # a passage at least as similar to the claim contradicts it more strongly.
        best = max(evidence, key=lambda ev: ev.nli.entailment)
        rivals = max(
            (ev.nli.contradiction for ev in evidence if ev.similarity >= best.similarity),
            default=0.0,
        )
        if claim_text is not None and not numbers_covered(claim_text, best.chunk_text):
            e = 0.0  # entailment with a number the passage does not state earns no credit
        elif e >= rivals:
            return SUPPORTED, e
    if c >= contra_threshold and not imperative:
        return CONTRADICTED, c
    if overlap is not None:
        risk = support_risk(e, overlap)
        if risk < max_risk:
            return SUPPORTED, 1.0 - risk
    return NOT_FOUND, 1.0 - max(e, c)


def grounded_score(supported: int, total: int) -> float:
    return 100.0 * supported / total if total else 0.0


def build_report(
    claims: list[Claim],
    evidence: list[list[Evidence]],
    entail_threshold: float,
    contra_threshold: float,
    timings_ms: dict[str, int] | None = None,
) -> Report:
    results = []
    for claim, ev in zip(claims, evidence, strict=True):
        label, confidence = label_claim(
            ev, entail_threshold, contra_threshold, claim_text=claim.text
        )
        results.append(ClaimResult(claim, label, confidence, ev))
    counts = {label: sum(r.label == label for r in results) for label in LABELS}
    return Report(
        claims=results,
        grounded_score=grounded_score(counts[SUPPORTED], len(results)),
        counts=counts,
        timings_ms=timings_ms or {},
    )
