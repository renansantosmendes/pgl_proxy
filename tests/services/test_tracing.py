from types import SimpleNamespace

import httpx2
import pytest
from anthropic import APIError
from conftest import ANTHROPIC_MESSAGE_PAYLOAD, make_messages_body

from app.services import tracing


class FlushRecorder:
    """Stand-in for the Langfuse client that only counts flush calls."""

    def __init__(self):
        self.count = 0

    def flush(self):
        """Record one flush."""
        self.count += 1


@pytest.fixture
def flushes(monkeypatch):
    """Replace the Langfuse client used by the tracing helper.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Used to replace the client getter of the tracing module.

    Returns
    -------
    FlushRecorder
        The recorder that counts the flush calls.
    """
    recorder = FlushRecorder()
    monkeypatch.setattr(tracing, "get_client", lambda: recorder)
    return recorder


async def empty_stream():
    for _ in ():
        yield None


def test_flush_traces_calls_the_langfuse_client(flushes):
    tracing.flush_traces()

    assert flushes.count == 1


def test_chat_response_flushes_traces(authenticated_client, mock_openai_create, flushes):
    mock_openai_create.return_value = SimpleNamespace(
        model_dump=lambda: {"id": "x", "object": "chat.completion", "choices": []}
    )

    response = authenticated_client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "oi"}]},
    )

    assert response.status_code == 200
    assert flushes.count == 1


def test_streamed_chat_flushes_after_the_stream(authenticated_client, mock_openai_create, flushes):
    mock_openai_create.return_value = empty_stream()

    response = authenticated_client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "oi"}], "stream": True},
    )

    assert "[DONE]" in response.text
    assert flushes.count == 1


def test_embeddings_response_flushes_traces(authenticated_client, flushes, monkeypatch):
    from app.services.openai_client import openai_client

    async def fake_create(**_):
        return SimpleNamespace(model_dump=lambda: {"object": "list", "data": []})

    monkeypatch.setattr(openai_client.embeddings, "create", fake_create)

    response = authenticated_client.post(
        "/v1/embeddings", json={"model": "text-embedding-3-small", "input": "oi"}
    )

    assert response.status_code == 200
    assert flushes.count == 1


def test_messages_response_flushes_traces(authenticated_client, mock_anthropic_create, flushes):
    mock_anthropic_create.return_value = SimpleNamespace(
        model_dump=lambda **_: dict(ANTHROPIC_MESSAGE_PAYLOAD)
    )

    response = authenticated_client.post("/v1/messages", json=make_messages_body())

    assert response.status_code == 200
    assert flushes.count == 1


def test_provider_error_flushes_before_it_is_raised(
    authenticated_client, mock_anthropic_create, flushes
):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    mock_anthropic_create.side_effect = APIError("upstream detail", request=request, body=None)

    with pytest.raises(APIError):
        authenticated_client.post("/v1/messages", json=make_messages_body())

    assert flushes.count >= 1
