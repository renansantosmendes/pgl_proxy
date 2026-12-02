"""Per-student request budgets for chat and embeddings.

Each quota has its own limit and window, so an embeddings batch does not use
up the chat budget.
"""

import logging
from dataclasses import dataclass

from app.errors import QuotaExceededError
from app.limits import (
    EMBEDDING_RATE_LIMIT_MAX_REQUESTS,
    EMBEDDING_RATE_LIMIT_WINDOW_SECONDS,
    RATE_LIMIT_MAX_REQUESTS,
    RATE_LIMIT_WINDOW_SECONDS,
)
from app.observability import log_event
from app.repositories import rate_limits


@dataclass(frozen=True)
class Quota:
    """A request budget for one kind of call.

    Parameters
    ----------
    kind : str
        Name of the quota, a key of `RATE_LIMIT_TABLES` in the repository.
    max_requests : int
        How many requests may be made within one window.
    window_seconds : int
        Length of the fixed window, in seconds.
    description : str
        Words used in the error message, such as "requests".
    """

    kind: str
    max_requests: int
    window_seconds: int
    description: str


CHAT_QUOTA = Quota(
    kind="chat",
    max_requests=RATE_LIMIT_MAX_REQUESTS,
    window_seconds=RATE_LIMIT_WINDOW_SECONDS,
    description="requests",
)

EMBEDDINGS_QUOTA = Quota(
    kind="embeddings",
    max_requests=EMBEDDING_RATE_LIMIT_MAX_REQUESTS,
    window_seconds=EMBEDDING_RATE_LIMIT_WINDOW_SECONDS,
    description="embedding requests",
)


async def enforce_quota(registration_number: str, quota: Quota) -> None:
    """Consume one unit of the student's budget, or reject the request.

    Parameters
    ----------
    registration_number : str
        The student whose budget is consumed.
    quota : Quota
        The budget to consume.

    Raises
    ------
    QuotaExceededError
        If the student has already used the budget for the current window.

    Example
    -------
    >>> # Requires a reachable Neon database, so it is not run as a doctest.
    >>> # await enforce_quota("20230001", CHAT_QUOTA)
    """
    allowed = await rate_limits.check_and_increment_rate_limit(
        registration_number,
        quota.max_requests,
        quota.window_seconds,
        kind=quota.kind,
    )
    if not allowed:
        log_event(
            "quota.exceeded",
            logging.WARNING,
            registration_number=registration_number,
            kind=quota.kind,
            max_requests=quota.max_requests,
            window_seconds=quota.window_seconds,
        )
        raise QuotaExceededError(
            f"Rate limit exceeded: max {quota.max_requests} {quota.description} "
            f"per {quota.window_seconds}s"
        )
