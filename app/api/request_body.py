"""Read and validate the JSON body of the proxy requests."""

import json
import logging

from fastapi import Request

from app.errors import InvalidRequestError, RequestTooLargeError
from app.limits import MAX_REQUEST_BODY_BYTES
from app.observability import log_event


async def read_json_body(
    request: Request, max_bytes: int = MAX_REQUEST_BODY_BYTES
) -> dict:
    """Read the request body, enforce the size limit and parse it as JSON.

    Parameters
    ----------
    request : Request
        The incoming FastAPI request.
    max_bytes : int
        Largest body accepted, in bytes.

    Returns
    -------
    dict
        The parsed JSON object.

    Raises
    ------
    RequestTooLargeError
        If the body is larger than `max_bytes`.
    InvalidRequestError
        If the body is not valid JSON or is not a JSON object.
    """
    body = await request.body()
    if len(body) > max_bytes:
        raise RequestTooLargeError(f"Request body exceeds {max_bytes} bytes")

    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        raise InvalidRequestError("Request body is not valid JSON") from None

    if not isinstance(payload, dict):
        raise InvalidRequestError("Request body must be a JSON object")
    return payload


def log_dropped_fields(endpoint: str, payload: dict, allowed_fields: set[str]) -> None:
    """Log the names of the body fields that the proxy is about to drop.

    Only field names are logged, never their values, so a student's content
    or a `service_tier` value stays out of the logs.

    Parameters
    ----------
    endpoint : str
        The path of the endpoint that received the request.
    payload : dict
        The parsed request body, before sanitization.
    allowed_fields : set[str]
        The fields the endpoint forwards.

    Example
    -------
    >>> log_dropped_fields("/v1/embeddings", {"input": "a", "user": "x"}, {"input"})
    """
    dropped = sorted(set(payload) - allowed_fields)
    if dropped:
        log_event(
            "request.fields_dropped",
            logging.INFO,
            endpoint=endpoint,
            fields=dropped,
        )
