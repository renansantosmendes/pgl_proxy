"""Enforce the per-student request budgets for chat and embeddings."""

from fastapi import Depends, HTTPException

from app.auth.dependencies import require_active_registration_number
from app.db import check_and_increment_rate_limit
from app.limits import (
    EMBEDDING_RATE_LIMIT_MAX_REQUESTS,
    EMBEDDING_RATE_LIMIT_WINDOW_SECONDS,
    RATE_LIMIT_MAX_REQUESTS,
    RATE_LIMIT_WINDOW_SECONDS,
)


async def enforce_embedding_rate_limit(
    registration_number: str = Depends(require_active_registration_number),
) -> str:
    """Consume one unit of `registration_number`'s embeddings budget, or reject.

    Uses its own quota (`EMBEDDING_RATE_LIMIT_MAX_REQUESTS` per
    `EMBEDDING_RATE_LIMIT_WINDOW_SECONDS`), separate from the chat quota.

    Raises
    ------
    HTTPException
        429 if `registration_number` has used its embeddings quota for the
        current window.
    """
    allowed = await check_and_increment_rate_limit(
        registration_number,
        EMBEDDING_RATE_LIMIT_MAX_REQUESTS,
        EMBEDDING_RATE_LIMIT_WINDOW_SECONDS,
        kind="embeddings",
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Rate limit exceeded: max {EMBEDDING_RATE_LIMIT_MAX_REQUESTS} "
                f"embedding requests per {EMBEDDING_RATE_LIMIT_WINDOW_SECONDS}s"
            ),
        )
    return registration_number


async def enforce_rate_limit(
    registration_number: str = Depends(require_active_registration_number),
) -> str:
    """Consume one unit of `registration_number`'s request budget, or reject.

    Chains onto `require_active_registration_number`, so callers get both
    authentication and rate limiting from a single dependency.

    Raises
    ------
    HTTPException
        429 if `registration_number` has already made
        `RATE_LIMIT_MAX_REQUESTS` requests within the last
        `RATE_LIMIT_WINDOW_SECONDS`.
    """
    allowed = await check_and_increment_rate_limit(
        registration_number, RATE_LIMIT_MAX_REQUESTS, RATE_LIMIT_WINDOW_SECONDS
    )
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Rate limit exceeded: max {RATE_LIMIT_MAX_REQUESTS} requests "
                f"per {RATE_LIMIT_WINDOW_SECONDS}s"
            ),
        )
    return registration_number
