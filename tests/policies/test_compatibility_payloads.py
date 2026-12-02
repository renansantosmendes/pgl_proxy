import pytest

from app.errors import InvalidRequestError
from app.limits import (
    MAX_EMBEDDING_INPUTS,
    MAX_EMBEDDING_TOKENS,
    MAX_EMBEDDING_TOKENS_PER_INPUT,
)
from app.policies.payloads import (
    sanitize_count_tokens_payload,
    sanitize_embedding_payload,
    sanitize_messages_payload,
    sanitize_payload,
)


def test_embeddings_accept_token_arrays_as_sent_by_langchain():
    token_arrays = [[1, 2, 3], [4]]

    sanitized = sanitize_embedding_payload({"model": "text-embedding-3-small", "input": token_arrays})

    assert sanitized["input"] == token_arrays


@pytest.mark.parametrize(
    "token_arrays",
    [
        [[]],
        [[1, -2]],
        [[1, True]],
        [[1, "2"]],
        [[1.5]],
        [list(range(MAX_EMBEDDING_TOKENS_PER_INPUT + 1))],
    ],
)
def test_invalid_token_arrays_are_rejected(token_arrays):
    with pytest.raises(InvalidRequestError, match=r"[Tt]oken"):
        sanitize_embedding_payload({"input": token_arrays})


def test_token_arrays_over_the_request_total_are_rejected():
    per_input = MAX_EMBEDDING_TOKENS_PER_INPUT
    count = MAX_EMBEDDING_TOKENS // per_input + 1
    token_arrays = [list(range(per_input)) for _ in range(count)]

    with pytest.raises(InvalidRequestError, match="tokens in total"):
        sanitize_embedding_payload({"input": token_arrays})


def test_too_many_token_arrays_are_rejected():
    token_arrays = [[1]] * (MAX_EMBEDDING_INPUTS + 1)

    with pytest.raises(InvalidRequestError, match="texts"):
        sanitize_embedding_payload({"input": token_arrays})


def test_mixed_text_and_token_arrays_are_rejected():
    with pytest.raises(InvalidRequestError, match="'input' must be"):
        sanitize_embedding_payload({"input": ["hello", [1, 2]]})


def test_chat_fields_used_by_langchain_are_forwarded():
    payload = {
        "model": "gpt-4o-mini",
        "messages": [],
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "low",
        "parallel_tool_calls": False,
    }

    assert sanitize_payload(payload) == payload


def test_service_tier_is_never_forwarded_from_the_student():
    sanitized = sanitize_payload({"model": "gpt-4o-mini", "service_tier": "priority"})

    assert "service_tier" not in sanitized


def test_messages_thinking_is_forwarded_within_the_token_cap():
    payload = {
        "model": "claude-haiku-5-5",
        "max_tokens": 2048,
        "messages": [{"role": "user", "content": "oi"}],
        "thinking": {"type": "enabled", "budget_tokens": 1024},
    }

    sanitized = sanitize_messages_payload(payload)

    assert sanitized["thinking"] == {"type": "enabled", "budget_tokens": 1024}


def test_count_tokens_keeps_its_fields_and_drops_max_tokens():
    payload = {
        "model": "claude-haiku-5-5",
        "messages": [{"role": "user", "content": "oi"}],
        "system": "Be brief.",
        "max_tokens": 64,
        "metadata": {"user_id": "x"},
    }

    sanitized = sanitize_count_tokens_payload(payload)

    assert sanitized == {
        "model": "claude-haiku-5-5",
        "messages": [{"role": "user", "content": "oi"}],
        "system": "Be brief.",
    }


@pytest.mark.parametrize("messages", [None, [], "oi"])
def test_count_tokens_requires_non_empty_messages(messages):
    with pytest.raises(InvalidRequestError, match="'messages'"):
        sanitize_count_tokens_payload({"model": "claude-haiku-5-5", "messages": messages})
