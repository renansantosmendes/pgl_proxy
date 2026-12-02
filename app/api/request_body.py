"""Read and validate the JSON body of the proxy requests."""

import json

from fastapi import Request

from app.errors import InvalidRequestError, RequestTooLargeError
from app.limits import MAX_REQUEST_BODY_BYTES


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
