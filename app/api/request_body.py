"""Read and validate the JSON body of the proxy requests."""

import json

from fastapi import HTTPException, Request

from app.limits import MAX_REQUEST_BODY_BYTES


async def read_json_body(
    request: Request, max_bytes: int = MAX_REQUEST_BODY_BYTES
) -> dict:
    """Read the request body, enforcing the size limit, and parse it as JSON.

    Parameters
    ----------
    request:
        The incoming FastAPI request.

    Returns
    -------
    dict
        The parsed JSON object.

    Raises
    ------
    HTTPException
        413 if the body exceeds `MAX_REQUEST_BODY_BYTES`, or 400 if it is
        not a valid JSON object.
    """
    body = await request.body()
    if len(body) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Request body exceeds {max_bytes} bytes",
        )

    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400, detail="Request body is not valid JSON"
        ) from None

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=400, detail="Request body must be a JSON object"
        )
    return payload
