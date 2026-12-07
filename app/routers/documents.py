from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile

from app import errors
from app.pipeline import models
from app.pipeline.extract import MAX_BYTES
from app.routers.common import Repo, UserId, parse_id
from app.schemas import Document, DocumentList, DocumentRename, DocumentSummary, clean_name
from app.services import documents as service

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", status_code=201, response_model=Document)
def upload_document(
    user_id: UserId,
    repo: Repo,
    embedder: Annotated[object, Depends(models.get_embedder)],
    file: Annotated[UploadFile, File()],
    name: Annotated[str | None, Form()] = None,
):
    if name is not None and name.strip():
        try:
            name = clean_name(name)
        except ValueError as exc:
            raise errors.validation_error(str(exc)) from None
    else:
        name = None
    data = file.file.read(MAX_BYTES + 1)  # never read more than one byte past the limit
    return service.create_document(
        repo, embedder, user_id, filename=file.filename or "", data=data, name=name
    )


@router.get("", response_model=DocumentList)
def list_documents(user_id: UserId, repo: Repo):
    return {"items": repo.list_documents(user_id)}


@router.get("/{document_id}", response_model=Document)
def get_document(document_id: str, user_id: UserId, repo: Repo):
    row = repo.get_document(user_id, parse_id(document_id))
    if row is None:
        raise errors.not_found()
    return row


@router.patch("/{document_id}", response_model=DocumentSummary)
def rename_document(document_id: str, body: DocumentRename, user_id: UserId, repo: Repo):
    row = repo.rename_document(user_id, parse_id(document_id), body.name)
    if row is None:
        raise errors.not_found()
    return row


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: str, user_id: UserId, repo: Repo) -> Response:
    if not repo.delete_document(user_id, parse_id(document_id)):
        raise errors.not_found()
    return Response(status_code=204)
