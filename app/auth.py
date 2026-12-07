"""Verify the Supabase access token (JWT) and return the user id."""

from functools import lru_cache

import jwt
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jwt import PyJWKClient

from app import errors
from app.config import Settings, get_settings

_bearer = HTTPBearer(auto_error=False)
ASYMMETRIC = ["ES256", "RS256"]  # what Supabase's JWKS signing keys use


@lru_cache(maxsize=4)
def _jwks_client(url: str) -> PyJWKClient:
    # PyJWKClient caches the fetched keys, so warm Lambda requests don't refetch.
    return PyJWKClient(f"{url.rstrip('/')}/auth/v1/.well-known/jwks.json", cache_keys=True)


def verify_token(token: str, settings: Settings) -> str:
    """Return the user id (`sub`) of a valid Supabase token. Any problem -> 401."""
    try:
        alg = jwt.get_unverified_header(token).get("alg")
        if alg == "HS256":
            # Legacy shared-secret projects only. Never accept HS256 without a configured secret
            # (otherwise a public key could be abused as an HMAC secret).
            if not settings.supabase_jwt_secret:
                raise errors.unauthorized()
            key: object = settings.supabase_jwt_secret
            algorithms = ["HS256"]
        elif alg in ASYMMETRIC:
            if not settings.supabase_url:
                raise errors.unauthorized()
            key = _jwks_client(settings.supabase_url).get_signing_key_from_jwt(token).key
            algorithms = ASYMMETRIC
        else:
            raise errors.unauthorized()
        claims = jwt.decode(
            token,
            key,  # type: ignore[arg-type]
            algorithms=algorithms,
            audience="authenticated",
            options={"require": ["exp", "sub"]},
        )
    except errors.AppError:
        raise
    except Exception as exc:  # bad signature, expired, wrong audience, JWKS unreachable, ...
        raise errors.unauthorized() from exc
    sub = claims.get("sub")
    if not isinstance(sub, str) or not sub:
        raise errors.unauthorized()
    return sub


def get_current_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    settings: Settings = Depends(get_settings),
) -> str:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise errors.unauthorized()
    return verify_token(credentials.credentials, settings)
