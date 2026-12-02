import pytest
from conftest import make_messages_body

from app.errors import InvalidRequestError
from app.limits import MAX_TOKENS_LIMIT
from app.policies.payloads import sanitize_messages_payload


def test_sanitize_messages_payload_drops_unknown_and_student_metadata():
    sanitized = sanitize_messages_payload(
        make_messages_body(metadata={"user_id": "x"}, service_tier="priority")
    )

    assert "metadata" not in sanitized
    assert "service_tier" not in sanitized
    assert sanitized["max_tokens"] == 64


def test_sanitize_messages_payload_keeps_system_and_stream():
    sanitized = sanitize_messages_payload(make_messages_body(system="Seja breve.", stream=True))

    assert sanitized["system"] == "Seja breve."
    assert sanitized["stream"] is True


@pytest.mark.parametrize("max_tokens", [1, MAX_TOKENS_LIMIT])
def test_max_tokens_within_bounds_is_accepted(max_tokens):
    assert sanitize_messages_payload(make_messages_body(max_tokens=max_tokens))["max_tokens"] == max_tokens


@pytest.mark.parametrize("max_tokens", [None, 0, -1, MAX_TOKENS_LIMIT + 1, "64", True, 1.5])
def test_invalid_max_tokens_is_rejected(max_tokens):
    body = make_messages_body()
    body["max_tokens"] = max_tokens

    with pytest.raises(InvalidRequestError, match="max_tokens"):
        sanitize_messages_payload(body)


@pytest.mark.parametrize("messages", [None, [], "oi"])
def test_messages_must_be_a_non_empty_list(messages):
    with pytest.raises(InvalidRequestError, match="'messages'"):
        sanitize_messages_payload(make_messages_body(messages=messages))
