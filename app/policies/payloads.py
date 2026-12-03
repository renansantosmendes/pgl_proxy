"""Field allowlists and size checks for the request bodies sent to the providers."""

from typing import Any

from app.errors import InvalidRequestError
from app.limits import (
    MAX_EMBEDDING_CHARS,
    MAX_EMBEDDING_DIMENSIONS,
    MAX_EMBEDDING_INPUTS,
    MAX_EMBEDDING_TOKENS,
    MAX_EMBEDDING_TOKENS_PER_INPUT,
    MAX_N,
    MAX_TOKENS_LIMIT,
)

#: The only OpenAI chat completion fields the proxy will forward. Anything
#: else in the student's request body is dropped, which both keeps unknown
#: fields from reaching the OpenAI SDK call and prevents a student payload
#: from colliding with the `langfuse_*` kwargs this proxy adds itself.
#: `service_tier` is deliberately absent: it changes the price and priority of
#: a call, so only the proxy may set it.
ALLOWED_PAYLOAD_FIELDS: set[str] = {
    "model",
    "messages",
    "stream",
    "stream_options",
    "temperature",
    "top_p",
    "max_tokens",
    "max_completion_tokens",
    "reasoning_effort",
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
    "parallel_tool_calls",
}

#: The only Messages API fields the proxy will forward. The student's own
#: `metadata` is dropped: the proxy sets `metadata.user_id` itself, so the
#: Anthropic usage reports carry the registration number. `thinking` is kept,
#: and its budget stays below `max_tokens`, which is capped. `temperature`,
#: `top_p` and `top_k` are not forwarded: claude-haiku-5-5 rejects them with a
#: 400 ("deprecated for this model"), and ChatAnthropic sends `temperature` by default.
ALLOWED_MESSAGES_FIELDS: set[str] = {
    "model",
    "messages",
    "max_tokens",
    "system",
    "stream",
    "stop_sequences",
    "tools",
    "tool_choice",
    "thinking",
}

#: The only fields the Anthropic token counting endpoint accepts. It does not
#: generate text, so `max_tokens` is not part of it.
ALLOWED_COUNT_TOKENS_FIELDS: set[str] = {
    "model",
    "messages",
    "system",
    "tools",
    "tool_choice",
    "thinking",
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

    _check_messages(sanitized.get("messages"))
    return sanitized


def sanitize_count_tokens_payload(payload: dict) -> dict:
    """Drop unknown fields of a token counting request.

    Parameters
    ----------
    payload : dict
        The student's parsed JSON request body.

    Returns
    -------
    dict
        Only the keys in ALLOWED_COUNT_TOKENS_FIELDS, ready to forward to the
        Anthropic SDK.

    Raises
    ------
    InvalidRequestError
        If `messages` is not a non-empty list.
    """
    sanitized = {k: v for k, v in payload.items() if k in ALLOWED_COUNT_TOKENS_FIELDS}
    _check_messages(sanitized.get("messages"))
    return sanitized


def _check_messages(messages: Any) -> None:
    """Check that the messages of a request form a non-empty list.

    Parameters
    ----------
    messages : Any
        The `messages` value of the request body.

    Raises
    ------
    InvalidRequestError
        If `messages` is not a non-empty list.
    """
    if not isinstance(messages, list) or not messages:
        raise InvalidRequestError("Field 'messages' must be a non-empty list")


def is_token_array_input(texts: Any) -> bool:
    """Tell whether an embeddings `input` is a list of token arrays.

    The OpenAI SDK sends token ids this way when `check_embedding_ctx_length`
    is on (LangChain's default for `OpenAIEmbeddings`).

    Parameters
    ----------
    texts : Any
        The `input` value of the request body.

    Returns
    -------
    bool
        True when `texts` is a non-empty list whose items are all lists.

    Example
    -------
    >>> is_token_array_input([[1, 2], [3]])
    True
    >>> is_token_array_input(["hello"])
    False
    """
    return (
        isinstance(texts, list)
        and bool(texts)
        and all(isinstance(item, list) for item in texts)
    )


def check_text_inputs(texts: Any) -> None:
    """Check the limits of an embeddings `input` made of texts.

    Parameters
    ----------
    texts : Any
        The `input` value, already wrapped in a list when it was one text.

    Raises
    ------
    InvalidRequestError
        If `texts` is not a non-empty list of strings, has more than
        MAX_EMBEDDING_INPUTS items, or has more than MAX_EMBEDDING_CHARS
        characters in total.
    """
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        raise InvalidRequestError("Field 'input' must be a text or a non-empty list of texts")
    if len(texts) > MAX_EMBEDDING_INPUTS:
        raise InvalidRequestError(f"'input' must have at most {MAX_EMBEDDING_INPUTS} texts")
    if sum(len(t) for t in texts) > MAX_EMBEDDING_CHARS:
        raise InvalidRequestError(
            f"'input' must have at most {MAX_EMBEDDING_CHARS} characters in total"
        )


def check_token_inputs(token_arrays: list) -> None:
    """Check the limits of an embeddings `input` made of token arrays.

    Parameters
    ----------
    token_arrays : list
        One list of token ids per input.

    Raises
    ------
    InvalidRequestError
        If there are too many inputs, an array is empty, holds something that
        is not a non-negative integer, or exceeds MAX_EMBEDDING_TOKENS_PER_INPUT,
        or if the total goes over MAX_EMBEDDING_TOKENS.
    """
    if len(token_arrays) > MAX_EMBEDDING_INPUTS:
        raise InvalidRequestError(f"'input' must have at most {MAX_EMBEDDING_INPUTS} texts")
    total_tokens = 0
    for tokens in token_arrays:
        if not tokens or len(tokens) > MAX_EMBEDDING_TOKENS_PER_INPUT:
            raise InvalidRequestError(
                "Each token array in 'input' must have 1 to "
                f"{MAX_EMBEDDING_TOKENS_PER_INPUT} tokens"
            )
        if not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in tokens):
            raise InvalidRequestError("Token arrays in 'input' must contain non-negative integers")
        total_tokens += len(tokens)
    if total_tokens > MAX_EMBEDDING_TOKENS:
        raise InvalidRequestError(
            f"'input' must have at most {MAX_EMBEDDING_TOKENS} tokens in total"
        )


def sanitize_embedding_payload(payload: dict) -> dict:
    """Drop unknown fields and enforce the limits of an embeddings request.

    The `input` can be one text, a list of texts, or a list of token arrays.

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
        If `input` breaks one of its limits, or if `dimensions` is outside
        1..MAX_EMBEDDING_DIMENSIONS.
    """
    sanitized = {k: v for k, v in payload.items() if k in ALLOWED_EMBEDDING_FIELDS}

    texts = sanitized.get("input")
    if isinstance(texts, str):
        texts = [texts]
    if is_token_array_input(texts):
        check_token_inputs(texts)
    else:
        check_text_inputs(texts)

    dimensions = sanitized.get("dimensions")
    if dimensions is not None and (
        not isinstance(dimensions, int)
        or not 1 <= dimensions <= MAX_EMBEDDING_DIMENSIONS
    ):
        raise InvalidRequestError(
            f"'dimensions' must be an integer between 1 and {MAX_EMBEDDING_DIMENSIONS}"
        )

    return sanitized
