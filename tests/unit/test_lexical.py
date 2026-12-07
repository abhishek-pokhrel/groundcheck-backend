import pytest

from app.pipeline.lexical import (
    contains_claim,
    content_words,
    has_negation,
    is_imperative,
    numbers,
    numbers_covered,
    overlap_score,
    safe_overlap,
)


def test_content_words_drop_stopwords_and_case():
    assert content_words("The Shop OPENS at nine!") == {"shop", "opens", "nine"}


def test_overlap_share():
    assert overlap_score("shop opens nine", "The shop opens at nine.") == 1.0
    assert overlap_score("the of and", "anything") == 0.0


def test_numbers_ignore_thousands_separators():
    assert numbers("Pay 1,000 dollars in 2026 or 3.5 later") == {"1000", "2026", "3.5"}


def test_number_words_equal_their_digits():
    assert numbers("a maximum of five (5) days") == {"5"}
    assert numbers("ten days") == {"10"}


@pytest.mark.parametrize(
    "text",
    [
        "It is not allowed.",
        "You cannot park.",
        "They don't open.",
        "They don’t open.",
        "Never leave it.",
    ],
)
def test_negation_detected(text):
    assert has_negation(text)


def test_no_negation():
    assert not has_negation("Parking is free on weekends.")


@pytest.mark.parametrize(
    "text", ["Cut the bread into pieces.", "Pour it in.", "Don't open the lid."]
)
def test_imperatives(text):
    assert is_imperative(text)


@pytest.mark.parametrize(
    "text", ["Cutting bread is easy.", "The shop opens at nine.", "", "You can cut it."]
)
def test_statements_are_not_imperatives(text):
    assert not is_imperative(text)


def test_safe_overlap_is_soft_but_keeps_the_number_and_negation_guards():
    doc = "Employees may carry over five unused vacation days each year."
    assert safe_overlap("Employees carry over days.", doc) == 1.0  # short claims still score
    assert safe_overlap("Staff carry over days.", doc) == 2 / 3  # partial overlap is partial
    assert safe_overlap("Employees may carry over ten unused vacation days.", doc) == 0.0
    assert safe_overlap("Employees may not carry over unused vacation days.", doc) == 0.0


def test_overlap_is_scored_sentence_by_sentence():
    chunk = "All laptops carry a two-year warranty. Phones and tablets carry a one-year warranty."
    # words come from sentence 2, the number from sentence 1: neither sentence alone fits
    assert safe_overlap("Phones have a two-year warranty.", chunk) < 0.8
    assert safe_overlap("Laptops carry a two-year warranty.", chunk) > 0.7


def test_contains_claim_ignores_case_and_punctuation():
    chunk = "Opened software, gift cards and custom-made items cannot be returned."
    assert contains_claim("gift cards and custom-made items cannot be returned", chunk)
    assert not contains_claim("Gift cards can be returned.", chunk)
    assert not contains_claim("", chunk)


def test_numbers_covered_needs_a_sentence_about_the_claim():
    chunk = "Expense reports are due within 30 days. Meals are reimbursed up to $60 per day."
    assert not numbers_covered("Expense reports are due within 60 days.", chunk)
    assert numbers_covered("Expense reports are due within 30 days.", chunk)
    assert numbers_covered("Expense reports are always due.", chunk)  # no numbers: nothing to check


def test_report_and_provide_start_instructions():
    assert is_imperative("Report lost devices to the security team.")
    assert not is_imperative("Return shipping is free for faulty items.")
