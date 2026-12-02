from types import SimpleNamespace

import httpx
import pytest
from anthropic import APIError
from conftest import ACTIVE_REGISTRATION_NUMBER, make_messages_body, make_token

MESSAGE_PAYLOAD = {
    "id": "msg_test",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "Ola"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 12, "output_tokens": 3},
}


def make_message():
    return SimpleNamespace(model_dump=lambda **_: dict(MESSAGE_PAYLOAD))


def make_stream_event(payload):
    return SimpleNamespace(model_dump=lambda **_: payload)


async def anthropic_stream():
    events = [
        {"type": "message_start", "message": {"usage": {"input_tokens": 12}}},
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Ola"}},
        {"type": "message_delta", "usage": {"output_tokens": 3}},
        {"type": "message_stop"},
    ]
    for event in events:
        yield make_stream_event(event)


def events_named(proxy_events, name):
    return [event for event in proxy_events() if event["event"] == name]


def test_missing_authentication_returns_401(client):
    response = client.post("/v1/messages", json=make_messages_body())

    assert response.status_code == 401


def test_x_api_key_header_authenticates(
    client, mock_is_enrollment_active, mock_check_rate_limit, mock_anthropic_create
):
    client.headers["x-api-key"] = make_token()
    mock_anthropic_create.return_value = make_message()

    response = client.post("/v1/messages", json=make_messages_body())

    assert response.status_code == 200


def test_inactive_registration_number_returns_403(
    client, mock_is_enrollment_active, mock_anthropic_create
):
    client.headers["x-api-key"] = make_token("00000000")

    response = client.post("/v1/messages", json=make_messages_body())

    assert response.status_code == 403
    mock_anthropic_create.assert_not_awaited()


def test_openai_model_is_not_allowed_on_messages(authenticated_client, mock_anthropic_create):
    response = authenticated_client.post(
        "/v1/messages", json=make_messages_body(model="gpt-4o-mini")
    )

    assert response.status_code == 403
    mock_anthropic_create.assert_not_awaited()


def test_missing_max_tokens_returns_400(authenticated_client, mock_anthropic_create):
    body = make_messages_body()
    del body["max_tokens"]

    response = authenticated_client.post("/v1/messages", json=body)

    assert response.status_code == 400
    mock_anthropic_create.assert_not_awaited()


def test_max_tokens_above_the_cap_returns_400(authenticated_client, mock_anthropic_create):
    response = authenticated_client.post(
        "/v1/messages", json=make_messages_body(max_tokens=10_000)
    )

    assert response.status_code == 400
    mock_anthropic_create.assert_not_awaited()


def test_exhausted_quota_returns_429(
    authenticated_client, mock_check_rate_limit, mock_anthropic_create
):
    mock_check_rate_limit.return_value = False

    response = authenticated_client.post("/v1/messages", json=make_messages_body())

    assert response.status_code == 429
    mock_anthropic_create.assert_not_awaited()


def test_successful_message_is_returned_and_tagged_with_the_student(
    authenticated_client, mock_anthropic_create
):
    mock_anthropic_create.return_value = make_message()

    response = authenticated_client.post("/v1/messages", json=make_messages_body())

    assert response.status_code == 200
    assert response.json()["content"][0]["text"] == "Ola"
    kwargs = mock_anthropic_create.await_args.kwargs
    assert kwargs["model"] == "claude-haiku-5-5"
    assert kwargs["metadata"] == {"user_id": ACTIVE_REGISTRATION_NUMBER}


def test_student_metadata_is_replaced_by_the_proxy(
    authenticated_client, mock_anthropic_create
):
    mock_anthropic_create.return_value = make_message()

    authenticated_client.post(
        "/v1/messages", json=make_messages_body(metadata={"user_id": "someone-else"})
    )

    kwargs = mock_anthropic_create.await_args.kwargs
    assert kwargs["metadata"] == {"user_id": ACTIVE_REGISTRATION_NUMBER}


def test_streaming_relays_anthropic_events(authenticated_client, mock_anthropic_create):
    mock_anthropic_create.return_value = anthropic_stream()

    response = authenticated_client.post(
        "/v1/messages", json=make_messages_body(stream=True)
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: message_start\n" in response.text
    assert "event: content_block_delta\n" in response.text
    assert "event: message_stop\n" in response.text
    assert "[DONE]" not in response.text


def test_streamed_message_logs_usage_when_it_ends(
    authenticated_client, mock_anthropic_create, proxy_events
):
    mock_anthropic_create.return_value = anthropic_stream()

    authenticated_client.post("/v1/messages", json=make_messages_body(stream=True))

    succeeded = events_named(proxy_events, "completion.succeeded")
    assert succeeded[-1]["kind"] == "messages"
    assert succeeded[-1]["stream"] is True
    assert succeeded[-1]["usage"] == {"input_tokens": 12, "output_tokens": 3}


def test_anthropic_error_is_logged_and_raised(
    authenticated_client, mock_anthropic_create, proxy_events
):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    mock_anthropic_create.side_effect = APIError("upstream detail", request=request, body=None)

    with pytest.raises(APIError):
        authenticated_client.post("/v1/messages", json=make_messages_body())

    failed = events_named(proxy_events, "completion.failed")
    assert failed[-1]["kind"] == "messages"
    assert failed[-1]["error"] == "APIError"
    assert "upstream detail" not in str(proxy_events())
