from dataclasses import dataclass


@dataclass(frozen=True)
class Claim:
    """One checkable statement. `text == answer[start_char:end_char]`."""

    index: int
    text: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class Page:
    """One page of extracted text. `number` is 1-based, None for plain text files.

    `start_char` is where this page begins in the full document content.
    """

    number: int | None
    text: str
    start_char: int


@dataclass(frozen=True)
class Chunk:
    """A passage of a document. `text == content[start_char:end_char]`."""

    index: int
    text: str
    start_char: int
    end_char: int
    page: int | None


@dataclass(frozen=True)
class NLIProbs:
    entailment: float
    neutral: float
    contradiction: float


@dataclass(frozen=True)
class Evidence:
    """One retrieved passage for a claim (SPEC `Evidence`)."""

    rank: int  # 1 = most similar
    chunk_text: str
    page: int | None
    start_char: int
    end_char: int
    similarity: float
    nli: NLIProbs


@dataclass(frozen=True)
class ClaimResult:
    claim: Claim
    label: str  # "supported" | "contradicted" | "not_found"
    confidence: float
    evidence: list[Evidence]


@dataclass(frozen=True)
class Report:
    claims: list[ClaimResult]
    grounded_score: float  # 0..100
    counts: dict[str, int]  # supported / contradicted / not_found
    timings_ms: dict[str, int]
