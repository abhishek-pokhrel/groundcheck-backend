import pytest

from app.pipeline.report import build_report, grounded_score, label_claim, support_risk
from app.pipeline.types import Claim, Evidence, NLIProbs


def ev(e: float, c: float, rank: int = 1) -> Evidence:
    return Evidence(rank, "chunk", None, 0, 5, 0.9, NLIProbs(e, 1 - e - c, c))


def claim(i: int = 0) -> Claim:
    return Claim(i, f"claim {chr(97 + i)} text here", 0, 10)


def test_supported():
    assert label_claim([ev(0.9, 0.05)], 0.5, 0.5) == ("supported", 0.9)


def test_entail_threshold_is_inclusive():
    assert label_claim([ev(0.5, 0.1)], 0.5, 0.5)[0] == "supported"


def test_entail_equal_to_contradiction_is_supported():
    assert label_claim([ev(0.5, 0.5)], 0.5, 0.5) == ("supported", 0.5)


def test_contradicted_when_contradiction_beats_entailment():
    assert label_claim([ev(0.55, 0.6)], 0.5, 0.5) == ("contradicted", 0.6)


def test_contradicted():
    assert label_claim([ev(0.02, 0.94)], 0.5, 0.5) == ("contradicted", 0.94)


def test_not_found_confidence_is_one_minus_max():
    label, conf = label_claim([ev(0.2, 0.3)], 0.5, 0.5)
    assert label == "not_found"
    assert conf == pytest.approx(0.7)


def test_entail_above_threshold_but_contra_higher_yet_below_contra_threshold():
    # E=0.55 >= 0.5 but C=0.6 > E, and C < CONTRA threshold 0.7 -> falls through to not_found
    label, conf = label_claim([ev(0.55, 0.6)], 0.5, 0.7)
    assert label == "not_found"
    assert conf == pytest.approx(0.4)


def test_max_is_taken_across_passages():
    evidence = [ev(0.1, 0.1, 1), ev(0.8, 0.05, 2), ev(0.2, 0.7, 3)]
    # E=0.8, C=0.7 over different passages -> supported
    assert label_claim(evidence, 0.5, 0.5) == ("supported", 0.8)


def test_custom_thresholds():
    assert label_claim([ev(0.6, 0.1)], 0.7, 0.5)[0] == "not_found"
    assert label_claim([ev(0.3, 0.1)], 0.3, 0.5)[0] == "supported"


def test_no_evidence_is_not_found_with_full_confidence():
    assert label_claim([], 0.5, 0.5) == ("not_found", 1.0)


def test_grounded_score():
    assert grounded_score(1, 4) == 25.0
    assert grounded_score(4, 4) == 100.0
    assert grounded_score(0, 3) == 0.0


def test_grounded_score_with_zero_claims_is_zero():
    assert grounded_score(0, 0) == 0.0


def test_build_report_counts_and_score():
    claims = [claim(0), claim(1), claim(2), claim(3)]
    evidence = [[ev(0.9, 0.0)], [ev(0.0, 0.9)], [ev(0.1, 0.1)], [ev(0.1, 0.2)]]
    report = build_report(claims, evidence, 0.5, 0.5, {"nli": 12})
    assert [r.label for r in report.claims] == [
        "supported",
        "contradicted",
        "not_found",
        "not_found",
    ]
    assert report.counts == {"supported": 1, "contradicted": 1, "not_found": 2}
    assert report.grounded_score == 25.0
    assert report.timings_ms == {"nli": 12}


def test_build_report_empty():
    report = build_report([], [], 0.5, 0.5)
    assert report.grounded_score == 0.0
    assert report.counts == {"supported": 0, "contradicted": 0, "not_found": 0}


# ---- rule 3: support score from entailment and guarded word overlap; instruction handling ----
def ev_text(e, c, text):
    return Evidence(1, text, 1, 0, len(text), 0.9, NLIProbs(e, 0.0, c))


DOC = "Employees may carry over a maximum of five unused vacation days into the next calendar year."


def test_risk_falls_as_entailment_and_overlap_rise():
    assert support_risk(0.0, 0.0) > support_risk(0.3, 0.0) > support_risk(0.3, 0.8)
    assert 0.0 < support_risk(1.0, 1.0) < support_risk(0.0, 0.0) < 1.0


def test_close_paraphrase_the_nli_model_is_unsure_about_is_supported():
    claim = "Employees may carry over a maximum of five unused vacation days."
    label, conf = label_claim([ev_text(0.2, 0.1, DOC)], 0.5, 0.5, claim_text=claim)
    assert label == "supported" and conf > 0.8


def test_claim_with_no_support_in_the_passage_is_not_found():
    claim = "The cafeteria serves vegetarian lunches on Fridays."
    assert label_claim([ev_text(0.02, 0.1, DOC)], 0.5, 0.5, claim_text=claim)[0] == "not_found"


def test_a_confident_contradiction_is_never_overridden_by_overlap():
    swapped = "Employees may carry over a maximum of five unpaid vacation days."
    assert (
        label_claim([ev_text(0.01, 0.95, DOC)], 0.5, 0.5, claim_text=swapped)[0] == "contradicted"
    )


def test_a_changed_number_gets_no_credit_for_overlap():
    claim = "Employees may carry over a maximum of ten unused vacation days into the next year."
    assert label_claim([ev_text(0.2, 0.1, DOC)], 0.5, 0.5, claim_text=claim)[0] == "not_found"


def test_a_dropped_negation_gets_no_credit_for_overlap():
    doc = "Employees may not carry over a maximum of five unused vacation days."
    claim = "Employees may carry over a maximum of five unused vacation days."
    assert label_claim([ev_text(0.2, 0.1, doc)], 0.5, 0.5, claim_text=claim)[0] == "not_found"


def test_instruction_is_never_called_contradicted():
    claim = "Pour baking soda over the stain and scrub it."
    doc = "Method 1. Blot the urine. Rinse with cold water."
    label, conf = label_claim([ev_text(0.0, 0.99, doc)], 0.5, 0.5, claim_text=claim)
    assert label == "not_found" and conf == pytest.approx(0.01)


def test_statement_with_high_contradiction_is_still_contradicted():
    claim = "You can carry over ten days."
    assert label_claim([ev_text(0.02, 0.94, DOC)], 0.5, 0.5, claim_text=claim)[0] == "contradicted"


def test_without_claim_text_only_the_nli_rules_apply():
    assert label_claim([ev_text(0.2, 0.9, DOC)], 0.5, 0.5)[0] == "contradicted"
    assert label_claim([ev_text(0.2, 0.1, DOC)], 0.5, 0.5)[0] == "not_found"


def test_off_topic_passage_cannot_contradict():
    far = Evidence(1, "chunk", None, 0, 5, 0.3, NLIProbs(0.0, 0.01, 0.99))
    assert label_claim([far], 0.5, 0.5)[0] == "not_found"


def test_on_topic_passage_still_contradicts_at_the_gate():
    near = Evidence(1, "chunk", None, 0, 5, 0.4, NLIProbs(0.0, 0.01, 0.99))
    assert label_claim([near], 0.5, 0.5)[0] == "contradicted"


def test_off_topic_contradiction_is_ignored_but_on_topic_one_wins():
    far = Evidence(1, "far", None, 0, 3, 0.3, NLIProbs(0.0, 0.0, 1.0))
    near = Evidence(2, "near", None, 0, 4, 0.7, NLIProbs(0.0, 0.1, 0.9))
    label, conf = label_claim([far, near], 0.5, 0.5)
    assert label == "contradicted" and conf == pytest.approx(0.9)


def ev_sim(e, c, sim, text="chunk"):
    return Evidence(1, text, None, 0, len(text), sim, NLIProbs(e, 0.0, c))


def test_verbatim_claim_is_supported_even_if_nli_says_contradiction():
    text = "Confidential data must not be sent to personal email accounts."
    evidence = [ev_sim(0.0, 0.75, 0.7, text)]
    assert label_claim(evidence, 0.5, 0.5, claim_text=text) == ("supported", 1.0)


def test_verbatim_match_needs_every_word_in_order():
    text = "Employees may carry over five unused days."
    claim = "Employees may carry over six unused days."
    assert label_claim([ev_sim(0.0, 0.9, 0.9, text)], 0.5, 0.5, claim_text=claim)[0] != "supported"


def test_most_similar_passage_decides_when_entailment_and_contradiction_disagree():
    text = "Opened software, gift cards and custom-made items cannot be returned."
    entails = ev_sim(0.99, 0.0, 0.74, text)
    unrelated_contradiction = ev_sim(0.0, 1.0, 0.58, "Refunds for gift cards are store credit.")
    assert label_claim([entails, unrelated_contradiction], 0.5, 0.5)[0] == "supported"


def test_closer_contradicting_passage_beats_a_noisy_entailment():
    noisy = ev_sim(0.88, 0.0, 0.51, "Personal devices may access email through the app.")
    closer = ev_sim(0.0, 0.98, 0.72, "Confidential data must not be sent to personal email.")
    assert label_claim([noisy, closer], 0.5, 0.5)[0] == "contradicted"


def test_entailment_with_a_wrong_number_is_not_supported():
    text = "Expense reports must be submitted within 30 days. Meals are paid up to $60 per day."
    claim = "Expense reports are due within 60 days."
    label, _ = label_claim([ev_sim(0.83, 0.07, 0.6, text)], 0.5, 0.5, claim_text=claim)
    assert label != "supported"
