from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from anthropic import APIError
from conftest import make_messages_body, make_token

from app.limits import RATE_LIMIT_MAX_REQUESTS
from app.services.anthropic_client import anthropic_client


@pytest.fixture
def mock_anthropic_count(monkeypatch):
    """Replace the Anthropic token counting call with an AsyncMock.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Used to replace the count_tokens method of the shared client.

    Returns
    -------
    AsyncMock
        The mock that stands in for the counting call.
    """
    mock = AsyncMock(return_value=SimpleNamespace(model_dump=lambda **_: {"input_tokens": 14}))
    monkeypatch.setattr(anthropic_client.messages, "count_tokens", mock)
    return mock


def count_body(**overrides):
    body = make_messages_body(**overrides)
    body.pop("max_tokens")
    return body


def test_count_tokens_returns_the_input_token_count(
    authenticated_client, mock_anthropic_count
):
    response = authenticated_client.post("/v1/messages/count_tokens", json=count_body())

    assert response.status_code == 200
    assert response.json() == {"input_tokens": 14}


def test_count_tokens_accepts_the_x_api_key_header(
    client, mock_is_enrollment_active, mock_check_rate_limit, mock_anthropic_count
):
    client.headers["x-api-key"] = make_token()

    response = client.post("/v1/messages/count_tokens", json=count_body())

    assert response.status_code == 200


def test_count_tokens_does_not_send_max_tokens_or_metadata(
    authenticated_client, mock_anthropic_count
):
    authenticated_client.post(
        "/v1/messages/count_tokens",
        json=count_body(max_tokens=64, metadata={"user_id": "x"}),
    )

    kwargs = mock_anthropic_count.await_args.kwargs
    assert "max_tokens" not in kwargs
    assert "metadata" not in kwargs
    assert kwargs["model"] == "claude-haiku-5-5"


def test_count_tokens_requires_messages(authenticated_client, mock_anthropic_count):
    body = count_body()
    body["messages"] = []

    response = authenticated_client.post("/v1/messages/count_tokens", json=body)

    assert response.status_code == 400
    mock_anthropic_count.assert_not_awaited()


def test_count_tokens_rejects_other_models(authenticated_client, mock_anthropic_count):
    response = authenticated_client.post(
        "/v1/messages/count_tokens", json=count_body(model="gpt-4o-mini")
    )

    assert response.status_code == 403
    mock_anthropic_count.assert_not_awaited()


def test_count_tokens_shares_the_chat_quota(
    authenticated_client, mock_check_rate_limit, mock_anthropic_count
):
    mock_check_rate_limit.return_value = False

    response = authenticated_client.post("/v1/messages/count_tokens", json=count_body())

    assert response.status_code == 429
    assert mock_check_rate_limit.await_args.args[1] == RATE_LIMIT_MAX_REQUESTS


def test_count_tokens_upstream_error_is_logged_and_raised(
    authenticated_client, mock_anthropic_count, proxy_events
):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages/count_tokens")
    mock_anthropic_count.side_effect = APIError("upstream detail", request=request, body=None)

    with pytest.raises(APIError):
        authenticated_client.post("/v1/messages/count_tokens", json=count_body())

    failed = [event for event in proxy_events() if event["event"] == "completion.failed"]
    assert failed[-1]["kind"] == "count_tokens"
    assert "upstream detail" not in str(proxy_events())
