"""Field allowlists and size checks for the request bodies sent to OpenAI."""

from fastapi import HTTPException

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
    payload:
        The student's raw JSON request body.

    Returns
    -------
    dict
        Only the keys in `ALLOWED_PAYLOAD_FIELDS`, ready to forward to the
        OpenAI SDK.

    Raises
    ------
    HTTPException
        400 if `max_tokens`/`max_completion_tokens` exceeds
        `MAX_TOKENS_LIMIT`, or `n` exceeds `MAX_N`.
    """
    sanitized = {k: v for k, v in payload.items() if k in ALLOWED_PAYLOAD_FIELDS}

    for field in ("max_tokens", "max_completion_tokens"):
        value = sanitized.get(field)
        if isinstance(value, int) and value > MAX_TOKENS_LIMIT:
            raise HTTPException(
                status_code=400,
                detail=f"'{field}' must be <= {MAX_TOKENS_LIMIT}",
            )

    n = sanitized.get("n")
    if isinstance(n, int) and n > MAX_N:
        raise HTTPException(status_code=400, detail=f"'n' must be <= {MAX_N}")

    return sanitized


def sanitize_embedding_payload(payload: dict) -> dict:
    """Drop unknown fields and enforce the limits of an embeddings request.

    Parameters
    ----------
    payload:
        The student's parsed JSON request body.

    Returns
    -------
    dict
        Only the keys in `ALLOWED_EMBEDDING_FIELDS`, ready to forward to the
        OpenAI SDK.

    Raises
    ------
    HTTPException
        400 if `input` is not a text or a list of texts, if it has more than
        `MAX_EMBEDDING_INPUTS` items or more than `MAX_EMBEDDING_CHARS`
        characters, or if `dimensions` is outside 1..`MAX_EMBEDDING_DIMENSIONS`.
    """
    sanitized = {k: v for k, v in payload.items() if k in ALLOWED_EMBEDDING_FIELDS}

    texts = sanitized.get("input")
    if isinstance(texts, str):
        texts = [texts]
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
        raise HTTPException(
            status_code=400,
            detail="Field 'input' must be a text or a non-empty list of texts",
        )
    if len(texts) > MAX_EMBEDDING_INPUTS:
        raise HTTPException(
            status_code=400,
            detail=f"'input' must have at most {MAX_EMBEDDING_INPUTS} texts",
        )
    if sum(len(t) for t in texts) > MAX_EMBEDDING_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"'input' must have at most {MAX_EMBEDDING_CHARS} characters in total",
        )

    dimensions = sanitized.get("dimensions")
    if dimensions is not None and (
        not isinstance(dimensions, int)
        or not 1 <= dimensions <= MAX_EMBEDDING_DIMENSIONS
    ):
        raise HTTPException(
            status_code=400,
            detail=f"'dimensions' must be an integer between 1 and {MAX_EMBEDDING_DIMENSIONS}",
        )

    return sanitized
