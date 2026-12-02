from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from conftest import ACTIVE_REGISTRATION_NUMBER
from openai import APIError

from app.services.openai_client import openai_client

PROMPT_TEXT = "CONTENT-SECRET-PROMPT-XYZ"


@pytest.fixture
def mock_openai_embeddings(monkeypatch):
    """Replace the OpenAI embeddings call with an AsyncMock.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Used to replace the embeddings method of the shared client.

    Returns
    -------
    AsyncMock
        The mock that stands in for the embeddings call.
    """
    mock = AsyncMock()
    monkeypatch.setattr(openai_client.embeddings, "create", mock)
    return mock


def make_completion(usage):
    payload = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [],
        "usage": usage,
    }
    return SimpleNamespace(model_dump=lambda: payload)


async def chunk_stream():
    yield SimpleNamespace(model_dump_json=lambda: '{"id": "chatcmpl-test"}')


def chat_body():
    return {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": PROMPT_TEXT}],
    }


def events_named(proxy_events, name):
    return [event for event in proxy_events() if event["event"] == name]


def test_successful_chat_logs_model_usage_and_student(
    authenticated_client, mock_openai_create, proxy_events
):
    mock_openai_create.return_value = make_completion({"total_tokens": 7})

    authenticated_client.post("/v1/chat/completions", json=chat_body())

    succeeded = events_named(proxy_events, "completion.succeeded")
    assert succeeded[-1]["kind"] == "chat"
    assert succeeded[-1]["model"] == "gpt-4o-mini"
    assert succeeded[-1]["registration_number"] == ACTIVE_REGISTRATION_NUMBER
    assert succeeded[-1]["stream"] is False
    assert succeeded[-1]["usage"] == {"total_tokens": 7}


def test_prompt_text_never_reaches_the_logs(
    authenticated_client, mock_openai_create, proxy_events
):
    mock_openai_create.return_value = make_completion({"total_tokens": 7})

    authenticated_client.post("/v1/chat/completions", json=chat_body())

    assert PROMPT_TEXT not in str(proxy_events())


def test_streamed_chat_is_logged_when_the_stream_ends(
    authenticated_client, mock_openai_create, proxy_events
):
    mock_openai_create.return_value = chunk_stream()

    response = authenticated_client.post(
        "/v1/chat/completions", json={**chat_body(), "stream": True}
    )

    assert "[DONE]" in response.text
    succeeded = events_named(proxy_events, "completion.succeeded")
    assert succeeded[-1]["stream"] is True


def test_openai_error_is_logged_and_raised(
    authenticated_client, mock_openai_create, proxy_events
):
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_openai_create.side_effect = APIError("upstream detail", request=request, body=None)

    with pytest.raises(APIError):
        authenticated_client.post("/v1/chat/completions", json=chat_body())

    failed = events_named(proxy_events, "completion.failed")
    assert failed[-1]["error"] == "APIError"
    assert failed[-1]["kind"] == "chat"
    assert failed[-1]["level"] == "ERROR"
    assert "upstream detail" not in str(proxy_events())


def test_successful_embeddings_are_logged(
    authenticated_client, mock_openai_embeddings, proxy_events
):
    mock_openai_embeddings.return_value = make_completion({"total_tokens": 3})

    authenticated_client.post(
        "/v1/embeddings", json={"model": "text-embedding-3-small", "input": "oi"}
    )

    succeeded = events_named(proxy_events, "completion.succeeded")
    assert succeeded[-1]["kind"] == "embeddings"
    assert succeeded[-1]["model"] == "text-embedding-3-small"
