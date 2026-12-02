"""Authenticate students from the bearer JWT issued by pgl_auth_server."""

from typing import Optional

import jwt
from fastapi import Header, HTTPException

from app.config import JWT_SECRET_KEY
from app.db import is_enrollment_active


async def require_active_registration_number(
    authorization: Optional[str] = Header(default=None),
) -> str:
    """Resolve and validate the student's registration number from a bearer JWT.

    Students pass the JWT issued by `pgl_auth_server` (after it verifies
    their registration_number/senha) as the `api_key` in their
    OpenAI/LangChain client, which the SDK sends as an
    `Authorization: Bearer <token>` header. This verifies the token's
    signature/expiry, then re-checks that the registration number is
    still active in Neon.

    Parameters
    ----------
    authorization:
        The raw `Authorization` header, expected to be
        ``"Bearer <jwt>"``.

    Returns
    -------
    str
        The validated registration number (the token's ``sub`` claim).

    Raises
    ------
    HTTPException
        401 if the header is missing/malformed or the token is invalid or
        expired, or 403 if the registration number is not registered or is
        inactive.
    """
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=401,
            detail="Missing bearer token: set your pgl_auth access token as the api_key",
        )

    token = authorization[len("Bearer "):].strip()
    if not token:
        raise HTTPException(
            status_code=401,
            detail="Missing bearer token: set your pgl_auth access token as the api_key",
        )

    try:
        claims = jwt.decode(token, JWT_SECRET_KEY, algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=401,
            detail="Token expired: log in again with pgl_auth to get a new one",
        ) from None
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token") from None

    registration_number = claims.get("sub")
    if not registration_number:
        raise HTTPException(status_code=401, detail="Invalid token")

    if not await is_enrollment_active(registration_number):
        raise HTTPException(
            status_code=403,
            detail="Registration number not recognized or inactive",
        )

    return registration_number
