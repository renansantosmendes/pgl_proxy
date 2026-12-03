"""Messages route: POST /v1/messages, the native Anthropic protocol."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from app.api.dependencies import require_messages_quota
from app.api.openapi import (
    AUTH_ERROR_DESCRIPTIONS,
    BODY_ERROR_DESCRIPTIONS,
    COUNT_TOKENS_DESCRIPTION,
    COUNT_TOKENS_REQUEST_EXAMPLES,
    COUNT_TOKENS_RESPONSE_EXAMPLE,
    MESSAGES_DESCRIPTION,
    MESSAGES_REQUEST_EXAMPLES,
    MESSAGES_RESPONSE_EXAMPLE,
    MESSAGES_STREAM_EXAMPLE,
    QUOTA_ERROR_DESCRIPTIONS,
    TAG_ANTHROPIC,
    error_responses,
    json_request_body,
)
from app.api.request_body import log_dropped_fields, read_json_body
from app.policies.models import ALLOWED_ANTHROPIC_MODELS, validate_model
from app.policies.payloads import (
    ALLOWED_COUNT_TOKENS_FIELDS,
    ALLOWED_MESSAGES_FIELDS,
    sanitize_count_tokens_payload,
    sanitize_messages_payload,
)
from app.services.messages import count_message_tokens, create_message, stream_message
from app.services.tracing import flush_traces

router = APIRouter()


@router.post(
    "/v1/messages",
    tags=[TAG_ANTHROPIC],
    summary="Create a message (Anthropic)",
    description=MESSAGES_DESCRIPTION,
    responses={
        200: {
            "description": "The message, or an event stream when `stream` is true.",
            "content": {
                "application/json": {"example": MESSAGES_RESPONSE_EXAMPLE},
                "text/event-stream": {"example": MESSAGES_STREAM_EXAMPLE},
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
        "requestBody": json_request_body(MESSAGES_REQUEST_EXAMPLES),
    },
)
async def messages(
    request: Request,
    registration_number: str = Depends(require_messages_quota),
):
    """Forward a Messages API request to Anthropic on behalf of a student.

    This endpoint mirrors Anthropic's ``POST /v1/messages``, so LangChain's
    ``ChatAnthropic`` can use it by changing only ``base_url`` and ``api_key``.
    The student's token is sent in the ``x-api-key`` header, as the Anthropic
    SDK does by default.

    Parameters
    ----------
    request : Request
        The incoming request. Its JSON body must match the Messages request
        schema, with ``model``, ``max_tokens`` and ``messages``.
    registration_number : str
        The student whose chat quota was consumed by `require_messages_quota`.

    Returns
    -------
    JSONResponse | StreamingResponse
        The Messages response for regular requests, or a streamed response
        in Anthropic's server-sent events format when ``stream`` is true.
    """
    body = await read_json_body(request)
    log_dropped_fields("/v1/messages", body, ALLOWED_MESSAGES_FIELDS)
    payload = sanitize_messages_payload(body)
    validate_model(payload.get("model"), ALLOWED_ANTHROPIC_MODELS)

    if payload.get("stream", False):
        return StreamingResponse(
            stream_message(payload, registration_number),
            media_type="text/event-stream",
            background=BackgroundTask(flush_traces),
        )

    response = await create_message(payload, registration_number)
    return JSONResponse(content=response, background=BackgroundTask(flush_traces))


@router.post(
    "/v1/messages/count_tokens",
    tags=[TAG_ANTHROPIC],
    summary="Count the tokens of a message (Anthropic)",
    description=COUNT_TOKENS_DESCRIPTION,
    responses={
        200: {
            "description": "The number of input tokens.",
            "content": {"application/json": {"example": COUNT_TOKENS_RESPONSE_EXAMPLE}},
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
        "requestBody": json_request_body(COUNT_TOKENS_REQUEST_EXAMPLES),
    },
)
async def count_tokens(
    request: Request,
    registration_number: str = Depends(require_messages_quota),
):
    """Count the input tokens of a Messages request with Anthropic.

    This endpoint mirrors Anthropic's ``POST /v1/messages/count_tokens``, which
    LangChain's ``ChatAnthropic`` calls to count tokens. Nothing is generated.

    Parameters
    ----------
    request : Request
        The incoming request. Its body accepts model, messages, system, tools,
        tool_choice and thinking.
    registration_number : str
        The student whose chat quota was consumed by `require_messages_quota`.

    Returns
    -------
    JSONResponse
        The count, for example ``{"input_tokens": 14}``.
    """
    body = await read_json_body(request)
    log_dropped_fields("/v1/messages/count_tokens", body, ALLOWED_COUNT_TOKENS_FIELDS)
    payload = sanitize_count_tokens_payload(body)
    validate_model(payload.get("model"), ALLOWED_ANTHROPIC_MODELS)

    result = await count_message_tokens(payload, registration_number)
    return JSONResponse(content=result)
