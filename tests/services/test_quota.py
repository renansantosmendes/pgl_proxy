import pytest
from conftest import ACTIVE_REGISTRATION_NUMBER

from app.errors import QuotaExceededError
from app.limits import (
    EMBEDDING_RATE_LIMIT_MAX_REQUESTS,
    EMBEDDING_RATE_LIMIT_WINDOW_SECONDS,
    RATE_LIMIT_MAX_REQUESTS,
    RATE_LIMIT_WINDOW_SECONDS,
)
from app.services.quota import CHAT_QUOTA, EMBEDDINGS_QUOTA, enforce_quota


def test_chat_quota_matches_the_configured_limits():
    assert CHAT_QUOTA.kind == "chat"
    assert CHAT_QUOTA.max_requests == RATE_LIMIT_MAX_REQUESTS
    assert CHAT_QUOTA.window_seconds == RATE_LIMIT_WINDOW_SECONDS


def test_embeddings_quota_matches_the_configured_limits():
    assert EMBEDDINGS_QUOTA.kind == "embeddings"
    assert EMBEDDINGS_QUOTA.max_requests == EMBEDDING_RATE_LIMIT_MAX_REQUESTS
    assert EMBEDDINGS_QUOTA.window_seconds == EMBEDDING_RATE_LIMIT_WINDOW_SECONDS


@pytest.mark.parametrize("quota", [CHAT_QUOTA, EMBEDDINGS_QUOTA])
async def test_quota_with_budget_left_is_consumed_silently(
    mock_check_rate_limit, quota
):
    await enforce_quota(ACTIVE_REGISTRATION_NUMBER, quota)

    mock_check_rate_limit.assert_awaited_once_with(
        ACTIVE_REGISTRATION_NUMBER,
        quota.max_requests,
        quota.window_seconds,
        kind=quota.kind,
    )


async def test_chat_quota_exhausted_raises_with_limit_message(mock_check_rate_limit):
    mock_check_rate_limit.return_value = False

    with pytest.raises(QuotaExceededError) as exc_info:
        await enforce_quota(ACTIVE_REGISTRATION_NUMBER, CHAT_QUOTA)

    assert str(exc_info.value) == (
        f"Rate limit exceeded: max {RATE_LIMIT_MAX_REQUESTS} requests "
        f"per {RATE_LIMIT_WINDOW_SECONDS}s"
    )


async def test_embeddings_quota_exhausted_raises_with_limit_message(mock_check_rate_limit):
    mock_check_rate_limit.return_value = False

    with pytest.raises(QuotaExceededError) as exc_info:
        await enforce_quota(ACTIVE_REGISTRATION_NUMBER, EMBEDDINGS_QUOTA)

    assert str(exc_info.value) == (
        f"Rate limit exceeded: max {EMBEDDING_RATE_LIMIT_MAX_REQUESTS} embedding requests "
        f"per {EMBEDDING_RATE_LIMIT_WINDOW_SECONDS}s"
    )
