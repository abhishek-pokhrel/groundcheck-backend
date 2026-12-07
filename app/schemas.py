"""Pydantic models matching docs/SPEC.md section 5 exactly."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_validator


class DocumentSummary(BaseModel):
    id: UUID
    name: str
    source_type: Literal["pdf", "txt"]
    page_count: int | None
    char_count: int
    created_at: datetime
    updated_at: datetime


class Document(DocumentSummary):
    content: str


class DocumentList(BaseModel):
    items: list[DocumentSummary]


def clean_name(value: str) -> str:
    value = " ".join(value.split())
    if not value:
        raise ValueError("Name can't be empty.")
    if len(value) > 200:
        raise ValueError("Name must be 200 characters or fewer.")
    return value


class DocumentRename(BaseModel):
    name: str

    @field_validator("name")
    @classmethod
    def _clean(cls, v: str) -> str:
        return clean_name(v)


Label = Literal["supported", "contradicted", "not_found"]


class NLI(BaseModel):
    entailment: float
    neutral: float
    contradiction: float


class Evidence(BaseModel):
    rank: int
    chunk_text: str
    page: int | None
    start_char: int
    end_char: int
    similarity: float
    nli: NLI


class Claim(BaseModel):
    index: int
    text: str
    start_char: int
    end_char: int
    label: Label
    confidence: float
    evidence: list[Evidence]


class Counts(BaseModel):
    supported: int
    contradicted: int
    not_found: int


class CheckSummary(BaseModel):
    id: UUID
    document_id: UUID | None
    document_name: str
    question: str | None
    answer_preview: str
    grounded_score: float
    counts: Counts
    created_at: datetime


class CheckSettings(BaseModel):
    top_k: int
    entail_threshold: float
    contra_threshold: float
    embed_model: str
    nli_model: str


class CheckResult(BaseModel):
    id: UUID
    document_id: UUID | None
    document_name: str
    question: str | None
    grounded_score: float
    counts: Counts
    created_at: datetime
    answer: str
    claims: list[Claim]
    settings: CheckSettings
    latency_ms: int


class CheckList(BaseModel):
    items: list[CheckSummary]
    total: int


class CheckRequest(BaseModel):
    document_id: UUID | None = None
    document_text: str | None = None
    question: str | None = Field(default=None, max_length=1000)
    answer: str
    top_k: int | None = Field(default=None, ge=1, le=5)

    @field_validator("question")
    @classmethod
    def _question(cls, v: str | None) -> str | None:
        return (v.strip() or None) if v is not None else None

    @field_validator("answer")
    @classmethod
    def _answer(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Please paste the AI's answer.")
        return v

    @model_validator(mode="after")
    def _exactly_one_source(self) -> "CheckRequest":
        has_text = self.document_text is not None and self.document_text.strip() != ""
        if (self.document_id is None) == (not has_text):
            raise ValueError("Send either document_id or document_text, not both and not neither.")
        return self
