"""Allowlists of the models students may request, and the obsolescence check."""

import logging
from typing import Optional

from app.errors import AccessDeniedError, InvalidRequestError
from app.observability import log_event

#: Set of model names students are allowed to request. Any request for a
#: model not in this set is rejected before it ever reaches OpenAI, which
#: keeps per-class costs predictable and prevents students from using
#: expensive models by accident (or on purpose).
ALLOWED_MODELS: set[str] = {
    "gpt-4o-mini",
    "gpt-4.1-mini",
    "gpt-4.1-nano",
    "gpt-5-nano",
    "gpt-5.4-mini",
    "gpt-5.6-luna",
    "gpt-6-luna",
}

#: Models that are current. Requests for any other model in ALLOWED_MODELS
#: still work, but the proxy logs a warning that the model is obsolete.
RECOMMENDED_MODELS: set[str] = {
    "gpt-5.6-luna",
    "gpt-6-luna",
}

#: Embedding models students may request. text-embedding-3-small is the
#: cheapest current OpenAI embedding model, so per-class costs stay predictable.
ALLOWED_EMBEDDING_MODELS: set[str] = {
    "text-embedding-3-small",
}

#: Claude models students may request through the Messages endpoint. Only
#: the Haiku 5.5 model is enabled for the course.
ALLOWED_ANTHROPIC_MODELS: set[str] = {
    "claude-haiku-5-5",
}


def validate_model(
    model_name: Optional[str], allowed_models: Optional[set[str]] = None
) -> None:
    """Ensure the requested model is on the class's allowlist.

    Parameters
    ----------
    model_name : Optional[str]
        The value of the "model" field from the student's request body,
        or None if the field was omitted entirely.
    allowed_models : Optional[set[str]]
        The allowlist of the endpoint being called. Defaults to
        ALLOWED_MODELS (the chat completions models).

    Raises
    ------
    InvalidRequestError
        If `model_name` is missing.
    AccessDeniedError
        If `model_name` is not present in `allowed_models`.

    Example
    -------
    >>> validate_model("gpt-4o-mini")
    >>> validate_model("text-embedding-3-small", ALLOWED_EMBEDDING_MODELS)
    """
    if allowed_models is None:
        allowed_models = ALLOWED_MODELS

    if not model_name:
        raise InvalidRequestError("Field 'model' is required")

    if model_name not in allowed_models:
        raise AccessDeniedError(
            f"Model '{model_name}' is not allowed. "
            f"Allowed models: {sorted(allowed_models)}"
        )

    if allowed_models is ALLOWED_MODELS and model_name not in RECOMMENDED_MODELS:
        log_event(
            "model.obsolete",
            logging.WARNING,
            model=model_name,
            recommended_models=sorted(RECOMMENDED_MODELS),
        )
