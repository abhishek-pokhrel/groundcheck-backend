"""PDF / plain text -> pages of text. Raises AppError with the SPEC error codes."""

import io
from dataclasses import dataclass
from pathlib import PurePath
from typing import Literal

from pypdf import PdfReader

from app import errors
from app.pipeline.types import Page

MAX_BYTES = 5 * 1024 * 1024
MAX_PAGES = 20
MAX_TXT_CHARS = 60_000
MIN_PDF_CHARS = 200
MIN_PDF_CHARS_PER_PAGE = 50
PAGE_SEPARATOR = "\n\n"


@dataclass(frozen=True)
class ExtractedDocument:
    source_type: Literal["pdf", "txt"]
    pages: list[Page]
    content: str  # pages joined; Page.start_char / Chunk offsets point into this
    page_count: int | None


def _build(source_type: Literal["pdf", "txt"], texts: list[str]) -> ExtractedDocument:
    pages: list[Page] = []
    pos = 0
    for i, text in enumerate(texts):
        number = i + 1 if source_type == "pdf" else None
        pages.append(Page(number=number, text=text, start_char=pos))
        pos += len(text) + len(PAGE_SEPARATOR)
    content = PAGE_SEPARATOR.join(texts)
    page_count = len(texts) if source_type == "pdf" else None
    return ExtractedDocument(source_type, pages, content, page_count)


def _read_pdf(data: bytes) -> ExtractedDocument:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise errors.document_unreadable()
        if len(reader.pages) > MAX_PAGES:
            raise errors.document_too_long()
        texts = [(page.extract_text() or "").strip() for page in reader.pages]
    except errors.AppError:
        raise
    except Exception as exc:  # corrupt or unsupported PDF
        raise errors.document_unreadable() from exc
    if not texts:
        raise errors.document_unreadable()
    total = sum(len("".join(t.split())) for t in texts)
    if total < MIN_PDF_CHARS or total / len(texts) < MIN_PDF_CHARS_PER_PAGE:
        raise errors.document_unreadable()
    return _build("pdf", texts)


def _read_txt(data: bytes) -> ExtractedDocument:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        raise errors.document_unreadable()
    if len(text) > MAX_TXT_CHARS:
        raise errors.document_too_long("This text file is longer than 60,000 characters.")
    return _build("txt", [text])


def extract_document(filename: str, data: bytes) -> ExtractedDocument:
    if len(data) > MAX_BYTES:
        raise errors.file_too_large()
    suffix = PurePath(filename).suffix.lower()
    if suffix == ".pdf":
        return _read_pdf(data)
    if suffix == ".txt":
        return _read_txt(data)
    raise errors.unsupported_file_type()


def extract_text(text: str) -> ExtractedDocument:
    """Raw pasted text (developer API, `document_text`)."""
    return _read_txt(text.encode("utf-8"))
