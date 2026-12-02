import pytest
from conftest import ACTIVE_REGISTRATION_NUMBER
from fastapi import HTTPException

from app.limits import (
    EMBEDDING_RATE_LIMIT_MAX_REQUESTS,
    EMBEDDING_RATE_LIMIT_WINDOW_SECONDS,
    RATE_LIMIT_MAX_REQUESTS,
    RATE_LIMIT_WINDOW_SECONDS,
)
from app.rate_limit.service import enforce_embedding_rate_limit, enforce_rate_limit

QUOTA_CASES = [
    (
        enforce_rate_limit,
        RATE_LIMIT_MAX_REQUESTS,
        RATE_LIMIT_WINDOW_SECONDS,
        {},
    ),
    (
        enforce_embedding_rate_limit,
        EMBEDDING_RATE_LIMIT_MAX_REQUESTS,
        EMBEDDING_RATE_LIMIT_WINDOW_SECONDS,
        {"kind": "embeddings"},
    ),
]


@pytest.mark.parametrize(("enforce", "max_requests", "window", "extra"), QUOTA_CASES)
async def test_quota_allows_request_and_returns_registration_number(
    mock_check_rate_limit, enforce, max_requests, window, extra
):
    registration_number = await enforce(ACTIVE_REGISTRATION_NUMBER)

    assert registration_number == ACTIVE_REGISTRATION_NUMBER
    mock_check_rate_limit.assert_awaited_once_with(
        ACTIVE_REGISTRATION_NUMBER, max_requests, window, **extra
    )


@pytest.mark.parametrize(("enforce", "max_requests", "window", "extra"), QUOTA_CASES)
async def test_quota_exhausted_raises_429(
    mock_check_rate_limit, enforce, max_requests, window, extra
):
    mock_check_rate_limit.return_value = False

    with pytest.raises(HTTPException) as exc_info:
        await enforce(ACTIVE_REGISTRATION_NUMBER)

    assert exc_info.value.status_code == 429
