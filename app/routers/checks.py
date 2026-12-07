from typing import Annotated

from fastapi import APIRouter, Depends, Query, Response

from app import errors
from app.config import Settings, get_settings
from app.pipeline import models
from app.routers.common import Repo, UserId, parse_id
from app.schemas import CheckList, CheckRequest, CheckResult
from app.services import checks as service

router = APIRouter(prefix="/checks", tags=["checks"])


@router.post("", status_code=201, response_model=CheckResult)
def create_check(
    body: CheckRequest,
    user_id: UserId,
    repo: Repo,
    embedder: Annotated[object, Depends(models.get_embedder)],
    nli: Annotated[object, Depends(models.get_nli)],
    settings: Annotated[Settings, Depends(get_settings)],
):
    return service.run_check(repo, embedder, nli, settings, user_id, body)


@router.get("", response_model=CheckList)
def list_checks(
    user_id: UserId,
    repo: Repo,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
):
    rows, total = repo.list_checks(user_id, limit, offset)
    return {"items": [service.to_summary(r) for r in rows], "total": total}


@router.get("/{check_id}", response_model=CheckResult)
def get_check(check_id: str, user_id: UserId, repo: Repo):
    found = repo.get_check(user_id, parse_id(check_id))
    if found is None:
        raise errors.not_found()
    return service.to_result(*found)


@router.delete("/{check_id}", status_code=204)
def delete_check(check_id: str, user_id: UserId, repo: Repo) -> Response:
    if not repo.delete_check(user_id, parse_id(check_id)):
        raise errors.not_found()
    return Response(status_code=204)
