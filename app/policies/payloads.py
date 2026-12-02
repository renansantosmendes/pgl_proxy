"""Field allowlists and size checks for the request bodies sent to the providers."""

from app.errors import InvalidRequestError
from app.limits import (
    MAX_EMBEDDING_CHARS,
    MAX_EMBEDDING_DIMENSIONS,
    MAX_EMBEDDING_INPUTS,
    MAX_N,
    MAX_TOKENS_LIMIT,
)

#: The only OpenAI chat completion fields the proxy will forward. Anything
#: else in the student's request body is dropped, which both keeps unknown
#: fields from reaching the OpenAI SDK call and prevents a student payload
#: from colliding with the `langfuse_*` kwargs this proxy adds itself.
ALLOWED_PAYLOAD_FIELDS: set[str] = {
    "model",
    "messages",
    "stream",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "n",
    "stop",
    "presence_penalty",
    "frequency_penalty",
    "logit_bias",
    "user",
    "seed",
    "response_format",
    "tools",
    "tool_choice",
}

#: The only Messages API fields the proxy will forward. The student's own
#: `metadata` is dropped: the proxy sets `metadata.user_id` itself, so the
#: Anthropic usage reports carry the registration number.
ALLOWED_MESSAGES_FIELDS: set[str] = {
    "model",
    "messages",
    "max_tokens",
    "system",
    "stream",
    "temperature",
    "top_p",
    "top_k",
    "stop_sequences",
    "tools",
    "tool_choice",
}

#: The only embeddings request fields the proxy will forward.
ALLOWED_EMBEDDING_FIELDS: set[str] = {
    "model",
    "input",
    "encoding_format",
    "dimensions",
}


def sanitize_payload(payload: dict) -> dict:
    """Drop unknown fields and enforce cost caps on the request body.

    Parameters
    ----------
    payload : dict
        The student's raw JSON request body.

    Returns
    -------
    dict
        Only the keys in ALLOWED_PAYLOAD_FIELDS, ready to forward to the
        OpenAI SDK.

    Raises
    ------
    InvalidRequestError
        If `max_tokens` or `max_completion_tokens` exceeds MAX_TOKENS_LIMIT,
        or `n` exceeds MAX_N.

    Example
    -------
    >>> sanitize_payload({"model": "gpt-4o-mini", "metadata": {}})
    {'model': 'gpt-4o-mini'}
    """
    sanitized = {k: v for k, v in payload.items() if k in ALLOWED_PAYLOAD_FIELDS}

    for field in ("max_tokens", "max_completion_tokens"):
        value = sanitized.get(field)
        if isinstance(value, int) and value > MAX_TOKENS_LIMIT:
            raise InvalidRequestError(f"'{field}' must be <= {MAX_TOKENS_LIMIT}")

    n = sanitized.get("n")
    if isinstance(n, int) and n > MAX_N:
        raise InvalidRequestError(f"'n' must be <= {MAX_N}")

    return sanitized


def sanitize_messages_payload(payload: dict) -> dict:
    """Drop unknown fields and enforce the limits of a Messages request.

    Parameters
    ----------
    payload : dict
        The student's parsed JSON request body.

    Returns
    -------
    dict
        Only the keys in ALLOWED_MESSAGES_FIELDS, ready to forward to the
        Anthropic SDK.

    Raises
    ------
    InvalidRequestError
        If `max_tokens` is missing, is not an integer from 1 to
        MAX_TOKENS_LIMIT, or if `messages` is not a non-empty list.

    Example
    -------
    >>> sanitize_messages_payload(
    ...     {"model": "claude-haiku-5-5", "max_tokens": 64, "messages": [], "x": 1}
    ... )
    Traceback (most recent call last):
    ...
    app.errors.InvalidRequestError: Field 'messages' must be a non-empty list
    """
    sanitized = {k: v for k, v in payload.items() if k in ALLOWED_MESSAGES_FIELDS}

    max_tokens = sanitized.get("max_tokens")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or not (
        1 <= max_tokens <= MAX_TOKENS_LIMIT
    ):
        raise InvalidRequestError(
            f"Field 'max_tokens' is required and must be an integer from 1 to {MAX_TOKENS_LIMIT}"
        )

    messages = sanitized.get("messages")
    if not isinstance(messages, list) or not messages:
        raise InvalidRequestError("Field 'messages' must be a non-empty list")

    return sanitized


def sanitize_embedding_payload(payload: dict) -> dict:
    """Drop unknown fields and enforce the limits of an embeddings request.

    Parameters
    ----------
    payload : dict
        The student's parsed JSON request body.

    Returns
    -------
    dict
        Only the keys in ALLOWED_EMBEDDING_FIELDS, ready to forward to the
        OpenAI SDK.

    Raises
    ------
    InvalidRequestError
        If `input` is not a text or a list of texts, if it has more than
        MAX_EMBEDDING_INPUTS items or more than MAX_EMBEDDING_CHARS
        characters, or if `dimensions` is outside 1..MAX_EMBEDDING_DIMENSIONS.
    """
    sanitized = {k: v for k, v in payload.items() if k in ALLOWED_EMBEDDING_FIELDS}

    texts = sanitized.get("input")
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        raise InvalidRequestError("Field 'input' must be a text or a non-empty list of texts")
    if len(texts) > MAX_EMBEDDING_INPUTS:
        raise InvalidRequestError(f"'input' must have at most {MAX_EMBEDDING_INPUTS} texts")
    if sum(len(t) for t in texts) > MAX_EMBEDDING_CHARS:
        raise InvalidRequestError(
            f"'input' must have at most {MAX_EMBEDDING_CHARS} characters in total"
        )

    dimensions = sanitized.get("dimensions")
    if dimensions is not None and (
        not isinstance(dimensions, int)
        or not 1 <= dimensions <= MAX_EMBEDDING_DIMENSIONS
    ):
        raise InvalidRequestError(
            f"'dimensions' must be an integer between 1 and {MAX_EMBEDDING_DIMENSIONS}"
        )

    return sanitized
