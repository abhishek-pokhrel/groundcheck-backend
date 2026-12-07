import pytest

from app.pipeline.claims import split_claims


def texts(answer: str) -> list[str]:
    return [c.text for c in split_claims(answer)]


def test_two_sentences():
    answer = "You can carry over 10 days. Unused days expire in March."
    assert texts(answer) == ["You can carry over 10 days.", "Unused days expire in March."]


def test_offsets_slice_back_to_text():
    answer = "  First claim is here.   Second claim is here too.\n\n- Third claim in a list.  "
    claims = split_claims(answer)
    assert len(claims) == 3
    for c in claims:
        assert answer[c.start_char : c.end_char] == c.text
    assert [c.index for c in claims] == [0, 1, 2]


def test_bullets_and_numbering_stripped_but_offsets_original():
    answer = (
        "Intro line goes here:\n- Employees get 20 days.\n"
        "* Managers get 25 days.\n3. Interns get none."
    )
    claims = split_claims(answer)
    # the intro line ends in ':' so it only introduces the list and is not a claim
    assert [c.text for c in claims] == [
        "Employees get 20 days.",
        "Managers get 25 days.",
        "Interns get none.",
    ]
    for c in claims:
        assert answer[c.start_char : c.end_char] == c.text


def test_markdown_heading_prefix_stripped():
    assert texts("## Leave policy summary here") == ["Leave policy summary here"]


def test_numbered_with_paren():
    assert texts("1) Days carry over in March.\n2) Part time staff differ.") == [
        "Days carry over in March.",
        "Part time staff differ.",
    ]


def test_filler_dropped():
    answer = "You can carry over 5 days. I hope this helps! Let me know if you have questions."
    assert texts(answer) == ["You can carry over 5 days."]


def test_short_fragments_dropped():
    assert texts("Sure! Yes. You can carry over five days.") == ["You can carry over five days."]


def test_semicolon_split_when_both_sides_long():
    answer = "Employees accrue two days monthly; unused days expire in March each year."
    assert texts(answer) == [
        "Employees accrue two days monthly",
        "unused days expire in March each year.",
    ]


def test_semicolon_kept_when_side_is_short():
    answer = "Leave is paid; see section four for the full details."
    assert texts(answer) == ["Leave is paid; see section four for the full details."]


def test_abbreviations_do_not_split():
    answer = "Dr. Smith approved the leave request on Monday."
    assert texts(answer) == [answer]


def test_decimal_numbers_do_not_split():
    answer = "Staff accrue 1.5 days per month of service."
    assert texts(answer) == [answer]


def test_unicode_offsets():
    answer = "Café staff get 5 days — très bien. Résumé review takes two weeks."
    claims = split_claims(answer)
    assert len(claims) == 2
    for c in claims:
        assert answer[c.start_char : c.end_char] == c.text


def test_windows_newlines():
    answer = "First claim goes here.\r\nSecond claim goes here."
    claims = split_claims(answer)
    assert [c.text for c in claims] == ["First claim goes here.", "Second claim goes here."]
    for c in claims:
        assert answer[c.start_char : c.end_char] == c.text


@pytest.mark.parametrize("answer", ["", "   \n\n  ", "Ok.", "- \n-"])
def test_empty_or_trivial_gives_no_claims(answer):
    assert split_claims(answer) == []


def test_lead_in_is_not_part_of_the_claim_but_offsets_stay_original():
    answer = "Based on the given passages, the shop opens at nine."
    (claim,) = split_claims(answer)
    assert claim.text == "the shop opens at nine."
    assert answer[claim.start_char : claim.end_char] == claim.text


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("According to the provided text, parking is free.", "parking is free."),
        ("Based on the passage, rent is due monthly.", "rent is due monthly."),
        ("Based on the information provided, we open at nine.", "we open at nine."),
    ],
)
def test_lead_in_variants(answer, expected):
    assert [c.text for c in split_claims(answer)] == [expected]


def test_sentence_that_only_introduces_a_list_is_not_a_claim():
    answer = "Here is how to cook brats according to the passages:\n- Boil them for ten minutes."
    assert [c.text for c in split_claims(answer)] == ["Boil them for ten minutes."]


def test_based_on_without_a_source_word_is_left_alone():
    answer = "Based on her experience, she recommends the second option."
    assert [c.text for c in split_claims(answer)] == [answer]
