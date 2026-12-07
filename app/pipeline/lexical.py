"""Plain word-level checks that sit beside the NLI model.

The NLI model is weak on two things this module covers: near word-for-word quotes from the document
(it can be unsure when the sentence sits inside a long chunk) and instructions such as "Pour the
mixture into a bowl" (NLI models are trained on statements, and can answer "contradiction" for a
verbatim instruction). Everything here is deterministic and cheap.
"""

import re

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_STOP = frozenset(
    "a an the and or but if of to in on at by for with from as is are was were be been being "
    "it its this that these those there their they them he she his her we you i our your not no "
    "do does did have has had will would can could should may might also than then so such into "
    "about over under more most some any each which who whom what when where how why".split()
)
_NEGATIONS = frozenset(
    "not no never cannot without none nobody nothing neither nor nowhere hardly".split()
)

# Common instruction verbs that start a command ("Cut the bread", "Do not open the lid").
_IMPERATIVE_VERBS = frozenset(
    """add apply ask avoid bake be blend boil bring brush buy call check choose clean click close
    combine consider cook cover create cut dip do don't drain dress drink dry eat enter fill find
    follow freeze fry get give go grab grind grease ground heat hold insert keep let lift limit
    look make measure mix move open order pack paint pick place plug pour press prepare pull
    push put reduce refer remove repeat replace rinse roll rub run save scrub season select set
    shake sign simmer slice spray spread squeeze stir stop store take test tie tighten top
    transfer try turn unplug use wait wash watch wipe wrap write report provide complete submit
    ensure notify""".split()
)


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower().replace("’", "'"))


def content_words(text: str) -> set[str]:
    return {w for w in _words(text) if w not in _STOP}


def overlap_score(claim: str, chunk: str) -> float:
    """Share of the claim's content words that also appear in the chunk (0..1)."""
    words = content_words(claim)
    return len(words & content_words(chunk)) / len(words) if words else 0.0


_NUMBER_WORDS = {
    w: str(i)
    for i, w in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen twenty".split()
    )
} | {
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "ninety": "90",
    "hundred": "100",
    "thousand": "1000",
    "million": "1000000",
}


def numbers(text: str) -> set[str]:
    """Numbers as digit strings: "1,000" -> "1000", "five" -> "5" (so "ten" is never "five (5)")."""
    found = {n.replace(",", "") for n in _NUMBER.findall(text)}
    return found | {_NUMBER_WORDS[w] for w in _words(text) if w in _NUMBER_WORDS}


def has_negation(text: str) -> bool:
    return any(w in _NEGATIONS or w.endswith("n't") for w in _words(text))


def is_imperative(text: str) -> bool:
    """A command: starts with an instruction verb (or "do not" / "never" + verb)."""
    words = _words(text)
    return bool(words) and words[0] in _IMPERATIVE_VERBS


_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+|\n+")


def _sentences(text: str) -> list[str]:
    return [p for p in _SENTENCE_BREAK.split(text) if p.strip()]


def safe_overlap(claim: str, chunk: str) -> float:
    """Best word overlap between the claim and ONE sentence of the passage.

    A sentence scores 0.0 when the claim and the sentence disagree on a number or on negation.
    Scoring sentence by sentence stops a passage that holds two facts from lending the claim a
    number from one and its words from the other ("Phones: two-year" vs "laptops two-year,
    phones one-year"). There is no minimum claim length, so short claims also get a soft score.
    """
    best = 0.0
    for sentence in _sentences(chunk) or [chunk]:
        if numbers(claim) - numbers(sentence) or has_negation(claim) != has_negation(sentence):
            continue
        best = max(best, overlap_score(claim, sentence))
    return best


def _plain(text: str) -> str:
    return " ".join(_words(text))


def contains_claim(claim: str, chunk: str) -> bool:
    """The claim appears in the passage word for word (ignoring case and punctuation)."""
    plain = _plain(claim)
    return bool(plain) and plain in _plain(chunk)


def numbers_covered(claim: str, chunk: str, min_overlap: float = 0.2) -> bool:
    """Every number in the claim sits in one sentence of the passage that is also about the claim.

    True when the claim has no numbers. The sentence must share at least `min_overlap` of the
    claim's content words, so a number in an unrelated sentence of the same passage does not count.
    """
    wanted = numbers(claim)
    return not wanted or any(
        wanted <= numbers(s) and overlap_score(claim, s) >= min_overlap
        for s in _sentences(chunk) or [chunk]
    )
