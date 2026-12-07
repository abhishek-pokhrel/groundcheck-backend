"""Upload flow: extract text -> validate -> chunk -> embed -> store."""

from typing import Any

from app.db import Repository
from app.pipeline.chunking import chunk_pages
from app.pipeline.embed import embed_texts
from app.pipeline.extract import extract_document


def create_document(
    repo: Repository,
    embedder: Any,
    user_id: str,
    *,
    filename: str,
    data: bytes,
    name: str | None,
) -> dict[str, Any]:
    doc = extract_document(filename, data)  # raises AppError with the SPEC codes
    chunks = chunk_pages(doc.pages)
    vectors = embed_texts(embedder, [c.text for c in chunks])
    return repo.create_document(
        user_id,
        name=name or filename,
        source_type=doc.source_type,
        page_count=doc.page_count,
        content=doc.content,
        chunks=[
            {
                "chunk_index": c.index,
                "text": c.text,
                "start_char": c.start_char,
                "end_char": c.end_char,
                "page": c.page,
                "embedding": vectors[i].tolist(),
            }
            for i, c in enumerate(chunks)
        ],
    )
