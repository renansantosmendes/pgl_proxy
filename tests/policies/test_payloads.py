import pytest
from fastapi import HTTPException

from app.limits import (
    MAX_EMBEDDING_CHARS,
    MAX_EMBEDDING_DIMENSIONS,
    MAX_EMBEDDING_INPUTS,
    MAX_N,
    MAX_TOKENS_LIMIT,
)
from app.policies.payloads import sanitize_embedding_payload, sanitize_payload


def test_sanitize_payload_drops_unknown_fields():
    sanitized = sanitize_payload(
        {"model": "gpt-4o-mini", "messages": [], "langfuse_session_id": "x"}
    )

    assert sanitized == {"model": "gpt-4o-mini", "messages": []}


def test_sanitize_payload_keeps_allowed_fields():
    payload = {"model": "gpt-4o-mini", "messages": [], "temperature": 0.2, "stream": True}

    assert sanitize_payload(payload) == payload


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
def test_sanitize_payload_accepts_token_limit_at_the_cap(field):
    sanitized = sanitize_payload({field: MAX_TOKENS_LIMIT})

    assert sanitized[field] == MAX_TOKENS_LIMIT


@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
def test_sanitize_payload_rejects_token_limit_above_the_cap(field):
    with pytest.raises(HTTPException) as exc_info:
        sanitize_payload({field: MAX_TOKENS_LIMIT + 1})

    assert exc_info.value.status_code == 400
    assert field in exc_info.value.detail


def test_sanitize_payload_rejects_more_than_max_completions():
    with pytest.raises(HTTPException) as exc_info:
        sanitize_payload({"n": MAX_N + 1})

    assert exc_info.value.status_code == 400


def test_sanitize_payload_ignores_non_integer_caps():
    sanitized = sanitize_payload({"max_tokens": "999999", "n": None})

    assert sanitized == {"max_tokens": "999999", "n": None}


def test_sanitize_embedding_payload_drops_unknown_fields():
    sanitized = sanitize_embedding_payload(
        {"model": "text-embedding-3-small", "input": "oi", "user": "abc"}
    )

    assert sanitized == {"model": "text-embedding-3-small", "input": "oi"}


def test_sanitize_embedding_payload_wraps_single_text_in_a_list():
    sanitized = sanitize_embedding_payload({"input": "oi"})

    assert sanitized["input"] == "oi"


@pytest.mark.parametrize(
    "texts",
    [
        "a" * 10,
        ["a", "b"],
    ],
)
def test_sanitize_embedding_payload_accepts_text_or_list_of_texts(texts):
    sanitized = sanitize_embedding_payload({"input": texts})

    assert sanitized["input"] == texts


@pytest.mark.parametrize("texts", [None, [], [1, 2], ["ok", 3], {"a": 1}])
def test_sanitize_embedding_payload_rejects_invalid_input(texts):
    with pytest.raises(HTTPException) as exc_info:
        sanitize_embedding_payload({"input": texts})

    assert exc_info.value.status_code == 400


def test_sanitize_embedding_payload_rejects_too_many_texts():
    with pytest.raises(HTTPException) as exc_info:
        sanitize_embedding_payload({"input": ["a"] * (MAX_EMBEDDING_INPUTS + 1)})

    assert exc_info.value.status_code == 400


def test_sanitize_embedding_payload_rejects_too_many_characters():
    texts = ["a" * MAX_EMBEDDING_CHARS, "b"]

    with pytest.raises(HTTPException) as exc_info:
        sanitize_embedding_payload({"input": texts})

    assert exc_info.value.status_code == 400


@pytest.mark.parametrize("dimensions", [1, MAX_EMBEDDING_DIMENSIONS])
def test_sanitize_embedding_payload_accepts_dimensions_within_bounds(dimensions):
    sanitized = sanitize_embedding_payload({"input": "oi", "dimensions": dimensions})

    assert sanitized["dimensions"] == dimensions


@pytest.mark.parametrize("dimensions", [0, MAX_EMBEDDING_DIMENSIONS + 1, "256", 1.5])
def test_sanitize_embedding_payload_rejects_dimensions_out_of_bounds(dimensions):
    with pytest.raises(HTTPException) as exc_info:
        sanitize_embedding_payload({"input": "oi", "dimensions": dimensions})

    assert exc_info.value.status_code == 400
