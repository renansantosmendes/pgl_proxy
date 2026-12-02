"""Chat completions route: POST /v1/chat/completions."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langfuse import propagate_attributes

from app.api.request_body import read_json_body
from app.policies.models import validate_model
from app.policies.payloads import sanitize_payload
from app.rate_limit.service import enforce_rate_limit
from app.services.openai_client import openai_client
from app.services.streaming import stream_chat_completion

router = APIRouter()


@router.post("/v1/chat/completions")
async def chat_completions(
    request: Request,
    registration_number: str = Depends(enforce_rate_limit),
):
    """Forward a chat completion request to OpenAI on behalf of a student.

    This endpoint mirrors OpenAI's ``POST /v1/chat/completions`` so that
    LangChain's ``ChatOpenAI`` (or the raw OpenAI SDK) can talk to it
    without any code changes beyond setting ``base_url``. Every call is
    traced in Langfuse automatically by the underlying client.

    Parameters
    ----------
    request:
        The incoming FastAPI request. Its JSON body is expected to match
        the OpenAI chat completions request schema (model, messages,
        stream, etc.).

    Returns
    -------
    dict | StreamingResponse
        The chat completion response for non-streaming requests, or a
        ``StreamingResponse`` that relays OpenAI's server-sent events for
        streaming requests (``"stream": true`` in the request body).

    Raises
    ------
    HTTPException
        401 if the bearer token (sent as the client's ``api_key``) is
        missing, malformed, invalid, or expired, 403 if the registration
        number is inactive or the requested model is not in
        ``ALLOWED_MODELS``, 429 if the registration number's rate limit
        was exceeded, 413 if the request body is too large, or 400 if the
        request has no model field or exceeds a cost cap.
    """
    payload = sanitize_payload(await read_json_body(request))

    validate_model(payload.get("model"))

    is_streaming = payload.get("stream", False)

    if is_streaming:
        return StreamingResponse(
            stream_chat_completion(payload, registration_number),
            media_type="text/event-stream",
        )

    with propagate_attributes(user_id=registration_number):
        completion = await openai_client.chat.completions.create(
            **payload,
            metadata={"registration_number": registration_number},
        )
    return JSONResponse(content=completion.model_dump())
