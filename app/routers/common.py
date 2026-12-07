from typing import Annotated
from uuid import UUID

from fastapi import Depends

from app import errors
from app.auth import get_current_user
from app.db import Repository, get_repository

UserId = Annotated[str, Depends(get_current_user)]
Repo = Annotated[Repository, Depends(get_repository)]


def parse_id(value: str) -> str:
    """A malformed id can't exist, so it's a 404 like any other unknown id."""
    try:
        return str(UUID(value))
    except ValueError:
        raise errors.not_found() from None
