"""FastAPI dependencies that authenticate the student and consume a quota.

The routes depend on these functions, not on the services directly, so the
order of checks (authentication, then quota) is defined in one place.
"""

from typing import Optional

from fastapi import Depends, Header

from app.services.authentication import authenticate_bearer_token, authenticate_token
from app.services.quota import CHAT_QUOTA, EMBEDDINGS_QUOTA, enforce_quota


async def require_registration_number(
    authorization: Optional[str] = Header(default=None),
    x_api_key: Optional[str] = Header(default=None),
) -> str:
    """Authenticate the request and return the student's registration number.

    The token may come in the ``Authorization: Bearer`` header (OpenAI SDK
    clients) or in the ``x-api-key`` header (Anthropic SDK clients). The
    bearer header wins when both are present.

    Parameters
    ----------
    authorization : Optional[str]
        The raw `Authorization` header sent by the client.
    x_api_key : Optional[str]
        The raw `x-api-key` header sent by the client.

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
    if authorization is None and x_api_key is not None and x_api_key.strip():
        return await authenticate_token(x_api_key.strip())
    return await authenticate_bearer_token(authorization)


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
