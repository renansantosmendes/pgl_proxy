"""FastAPI dependencies that authenticate the student and consume a quota.

The routes depend on these functions, not on the services directly, so the
order of checks (authentication, then quota) is defined in one place. The
security schemes declared here are what Swagger UI shows under "Authorize".
"""

from typing import Optional

from fastapi import Depends, Security
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer

from app.api.openapi import API_KEY_SCHEME_DESCRIPTION, BEARER_SCHEME_DESCRIPTION
from app.services.authentication import authenticate_bearer_token, authenticate_token
from app.services.quota import CHAT_QUOTA, EMBEDDINGS_QUOTA, enforce_quota

bearer_scheme = HTTPBearer(
    auto_error=False,
    scheme_name="BearerAuth",
    description=BEARER_SCHEME_DESCRIPTION,
)

api_key_scheme = APIKeyHeader(
    name="x-api-key",
    auto_error=False,
    scheme_name="ApiKeyAuth",
    description=API_KEY_SCHEME_DESCRIPTION,
)


async def require_registration_number(
    bearer: Optional[HTTPAuthorizationCredentials] = Security(bearer_scheme),
    api_key: Optional[str] = Security(api_key_scheme),
) -> str:
    """Authenticate the request and return the student's registration number.

    The token may come in the ``Authorization: Bearer`` header (OpenAI SDK
    clients) or in the ``x-api-key`` header (Anthropic SDK clients). The
    bearer header wins when both are present and carry a token.

    Parameters
    ----------
    bearer : Optional[HTTPAuthorizationCredentials]
        The parsed ``Authorization: Bearer`` header, or None when it is
        missing or does not use the Bearer scheme.
    api_key : Optional[str]
        The raw ``x-api-key`` header, or None when it is missing.

    Returns
    -------
    str
        The validated registration number.

    Raises
    ------
    AuthenticationError
        If no token is sent, or the token is invalid or expired.
    AccessDeniedError
        If the registration number is unknown or inactive.
    """
    if bearer is not None and bearer.credentials.strip():
        return await authenticate_token(bearer.credentials.strip())
    if api_key is not None and api_key.strip():
        return await authenticate_token(api_key.strip())
    return await authenticate_bearer_token(None)


async def require_chat_quota(
    registration_number: str = Depends(require_registration_number),
) -> str:
    """Authenticate the request and consume one chat request of the student.

    Parameters
    ----------
    registration_number : str
        The student resolved by `require_registration_number`.

    Returns
    -------
    str
        The registration number, once its chat quota has been consumed.

    Raises
    ------
    QuotaExceededError
        If the student has used the chat quota for the current window.
    """
    await enforce_quota(registration_number, CHAT_QUOTA)
    return registration_number


async def require_embeddings_quota(
    registration_number: str = Depends(require_registration_number),
) -> str:
    """Authenticate the request and consume one embeddings request of the student.

    Parameters
    ----------
    registration_number : str
        The student resolved by `require_registration_number`.

    Returns
    -------
    str
        The registration number, once its embeddings quota has been consumed.

    Raises
    ------
    QuotaExceededError
        If the student has used the embeddings quota for the current window.
    """
    await enforce_quota(registration_number, EMBEDDINGS_QUOTA)
    return registration_number


async def require_messages_quota(
    registration_number: str = Depends(require_registration_number),
) -> str:
    """Authenticate the request and consume one Messages API request.

    The Messages endpoint generates text, so it shares the chat quota.

    Parameters
    ----------
    registration_number : str
        The student resolved by `require_registration_number`.

    Returns
    -------
    str
        The registration number, once its chat quota has been consumed.

    Raises
    ------
    QuotaExceededError
        If the student has used the chat quota for the current window.
    """
    await enforce_quota(registration_number, CHAT_QUOTA)
    return registration_number
