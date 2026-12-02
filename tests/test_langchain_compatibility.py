from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from conftest import ACTIVE_REGISTRATION_NUMBER, ANTHROPIC_MESSAGE_PAYLOAD

from app.services.openai_client import openai_client

CHAT_PAYLOAD = {"id": "chatcmpl-test", "object": "chat.completion", "choices": []}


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
    mock = AsyncMock(
        return_value=SimpleNamespace(
            model_dump=lambda: {"object": "list", "data": [], "model": "text-embedding-3-small"}
        )
    )
    monkeypatch.setattr(openai_client.embeddings, "create", mock)
    return mock


async def empty_stream():
    for _ in ():
        yield None


def events_named(proxy_events, name):
    return [event for event in proxy_events() if event["event"] == name]


def test_embeddings_accept_token_arrays_from_langchain(
    authenticated_client, mock_openai_embeddings
):
    token_arrays = [[15496, 995], [9906]]

    response = authenticated_client.post(
        "/v1/embeddings",
        json={"model": "text-embedding-3-small", "input": token_arrays},
    )

    assert response.status_code == 200
    assert mock_openai_embeddings.await_args.kwargs["input"] == token_arrays


def test_embeddings_drop_unknown_fields_and_log_their_names(
    authenticated_client, mock_openai_embeddings, proxy_events
):
    authenticated_client.post(
        "/v1/embeddings",
        json={"model": "text-embedding-3-small", "input": "oi", "user": "student-42"},
    )

    assert "user" not in mock_openai_embeddings.await_args.kwargs
    dropped = events_named(proxy_events, "request.fields_dropped")
    assert dropped[-1]["endpoint"] == "/v1/embeddings"
    assert dropped[-1]["fields"] == ["user"]
    assert "student-42" not in str(proxy_events())


def test_chat_forwards_stream_options_used_for_usage(
    authenticated_client, mock_openai_create
):
    mock_openai_create.return_value = empty_stream()

    authenticated_client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "oi"}],
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    )

    assert mock_openai_create.await_args.kwargs["stream_options"] == {"include_usage": True}


def test_chat_service_tier_from_the_student_is_dropped_and_logged(
    authenticated_client, mock_openai_create, proxy_events
):
    mock_openai_create.return_value = SimpleNamespace(model_dump=lambda: dict(CHAT_PAYLOAD))

    authenticated_client.post(
        "/v1/chat/completions",
        json={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "oi"}],
            "service_tier": "priority",
        },
    )

    assert "service_tier" not in mock_openai_create.await_args.kwargs
    dropped = events_named(proxy_events, "request.fields_dropped")
    assert dropped[-1]["fields"] == ["service_tier"]
    assert "priority" not in str(proxy_events())


def test_messages_forward_thinking_to_anthropic(
    authenticated_client, mock_anthropic_create
):
    mock_anthropic_create.return_value = SimpleNamespace(
        model_dump=lambda **_: dict(ANTHROPIC_MESSAGE_PAYLOAD)
    )

    response = authenticated_client.post(
        "/v1/messages",
        json={
            "model": "claude-haiku-5-5",
            "max_tokens": 2048,
            "messages": [{"role": "user", "content": "oi"}],
            "thinking": {"type": "enabled", "budget_tokens": 1024},
        },
    )

    assert response.status_code == 200
    kwargs = mock_anthropic_create.await_args.kwargs
    assert kwargs["thinking"] == {"type": "enabled", "budget_tokens": 1024}
    assert kwargs["metadata"] == {"user_id": ACTIVE_REGISTRATION_NUMBER}
