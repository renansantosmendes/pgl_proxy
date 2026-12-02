"""Authenticate students from the bearer JWT issued by pgl_auth_server.

Students pass the JWT issued by `pgl_auth_server` (after it verifies their
registration_number/senha) as the `api_key` in their OpenAI/LangChain
client, which the SDK sends as an `Authorization: Bearer <token>` header.
"""

import logging
from typing import Optional

import jwt

from app.config import JWT_SECRET_KEY
from app.errors import AccessDeniedError, AuthenticationError
from app.observability import log_event
from app.repositories import students

MISSING_TOKEN_MESSAGE = (
    "Missing bearer token: set your pgl_auth access token as the api_key"
)
BEARER_PREFIX = "Bearer "


def extract_bearer_token(authorization: Optional[str]) -> str:
    """Return the token part of an `Authorization` header.

    Parameters
    ----------
    authorization : Optional[str]
        The raw header value, expected to be ``"Bearer <jwt>"``.

    Returns
    -------
    str
        The token, without the ``Bearer`` prefix and surrounding spaces.

    Raises
    ------
    AuthenticationError
        If the header is missing, does not use the Bearer scheme, or
        carries an empty token.

    Example
    -------
    >>> extract_bearer_token("Bearer abc.def.ghi")
    'abc.def.ghi'
    """
    if not authorization or not authorization.lower().startswith("bearer "):
        raise AuthenticationError(MISSING_TOKEN_MESSAGE)

    token = authorization[len(BEARER_PREFIX):].strip()
    if not token:
        raise AuthenticationError(MISSING_TOKEN_MESSAGE)
    return token


def decode_registration_number(token: str) -> str:
    """Verify the JWT signature and expiry and return the student's number.

    Parameters
    ----------
    token : str
        The JWT sent by the student.

    Returns
    -------
    str
        The registration number stored in the token's ``sub`` claim.

    Raises
    ------
    AuthenticationError
        If the token is expired, has an invalid signature or format, or has
        no ``sub`` claim.
    """
    try:
        claims = jwt.decode(token, JWT_SECRET_KEY, algorithms=["HS256"])
    except jwt.ExpiredSignatureError:
        raise AuthenticationError(
            "Token expired: log in again with pgl_auth to get a new one"
        ) from None
    except jwt.InvalidTokenError:
        raise AuthenticationError("Invalid token") from None

    registration_number = claims.get("sub")
    if not registration_number:
        raise AuthenticationError("Invalid token")
    return registration_number


async def authenticate_bearer_token(authorization: Optional[str]) -> str:
    """Resolve the student behind a bearer token and check the roster.

    Verifies the token, then re-checks that the registration number is still
    active in Neon, because a token stays valid for its whole TTL.

    Parameters
    ----------
    authorization : Optional[str]
        The raw `Authorization` header value.

    Returns
    -------
    str
        The validated registration number.

    Raises
    ------
    AuthenticationError
        If the header or the token is missing, malformed, invalid or expired.
    AccessDeniedError
        If the registration number is unknown or inactive.
    """
    token = extract_bearer_token(authorization)
    return await authenticate_token(token)


async def authenticate_token(token: str) -> str:
    """Resolve the student behind a raw JWT and check the roster.

    Used for both ways of sending the token: the ``Authorization: Bearer``
    header (OpenAI SDK clients) and the ``x-api-key`` header (Anthropic SDK
    clients, such as LangChain's ``ChatAnthropic``).

    Parameters
    ----------
    token : str
        The JWT issued by pgl_auth_server, without any prefix.

    Returns
    -------
    str
        The validated registration number.

    Raises
    ------
    AuthenticationError
        If the token is malformed, invalid or expired.
    AccessDeniedError
        If the registration number is unknown or inactive.
    """
    registration_number = decode_registration_number(token)

    if not await students.is_enrollment_active(registration_number):
        log_event(
            "auth.denied",
            logging.WARNING,
            registration_number=registration_number,
            reason="unknown_or_inactive",
        )
        raise AccessDeniedError("Registration number not recognized or inactive")
    return registration_number
