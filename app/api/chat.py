"""Chat completions route: POST /v1/chat/completions."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from app.api.dependencies import require_chat_quota
from app.api.openapi import (
    AUTH_ERROR_DESCRIPTIONS,
    BODY_ERROR_DESCRIPTIONS,
    CHAT_DESCRIPTION,
    CHAT_REQUEST_EXAMPLES,
    CHAT_RESPONSE_EXAMPLE,
    CHAT_STREAM_EXAMPLE,
    QUOTA_ERROR_DESCRIPTIONS,
    TAG_OPENAI,
    error_responses,
    json_request_body,
)
from app.api.request_body import log_dropped_fields, read_json_body
from app.policies.models import validate_model
from app.policies.payloads import ALLOWED_PAYLOAD_FIELDS, sanitize_payload
from app.services.completions import create_chat_completion, stream_chat_completion
from app.services.tracing import flush_traces

router = APIRouter()


@router.post(
    "/v1/chat/completions",
    tags=[TAG_OPENAI],
    summary="Create a chat completion (OpenAI)",
    description=CHAT_DESCRIPTION,
    responses={
        200: {
            "description": "The chat completion, or an event stream when `stream` is true.",
            "content": {
                "application/json": {"example": CHAT_RESPONSE_EXAMPLE},
                "text/event-stream": {"example": CHAT_STREAM_EXAMPLE},
            },
        },
        **error_responses(
            {
                **BODY_ERROR_DESCRIPTIONS,
                **AUTH_ERROR_DESCRIPTIONS,
                **QUOTA_ERROR_DESCRIPTIONS,
            }
        ),
    },
    openapi_extra={
        "requestBody": json_request_body(CHAT_REQUEST_EXAMPLES),
    },
)
async def chat_completions(
    request: Request,
    registration_number: str = Depends(require_chat_quota),
):
    """Forward a chat completion request to OpenAI on behalf of a student.

    This endpoint mirrors OpenAI's ``POST /v1/chat/completions`` so that
    LangChain's ``ChatOpenAI`` (or the raw OpenAI SDK) can talk to it
    without any code changes beyond setting ``base_url``. Every call is
    traced in Langfuse automatically by the underlying client.

    Parameters
    ----------
    request : Request
        The incoming request. Its JSON body is expected to match the OpenAI
        chat completions request schema (model, messages, stream, etc.).
    registration_number : str
        The student whose chat quota was consumed by `require_chat_quota`.

    Returns
    -------
    JSONResponse | StreamingResponse
        The chat completion for non-streaming requests, or a
        ``StreamingResponse`` that relays OpenAI's server-sent events when
        the body has ``"stream": true``.
    """
    body = await read_json_body(request)
    log_dropped_fields("/v1/chat/completions", body, ALLOWED_PAYLOAD_FIELDS)
    payload = sanitize_payload(body)
    validate_model(payload.get("model"))

    if payload.get("stream", False):
        return StreamingResponse(
            stream_chat_completion(payload, registration_number),
            media_type="text/event-stream",
            background=BackgroundTask(flush_traces),
        )

    completion = await create_chat_completion(payload, registration_number)
    return JSONResponse(content=completion, background=BackgroundTask(flush_traces))
