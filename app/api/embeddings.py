"""Embeddings route: POST /v1/embeddings."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from starlette.background import BackgroundTask

from app.api.dependencies import require_embeddings_quota
from app.api.openapi import (
    AUTH_ERROR_DESCRIPTIONS,
    BODY_ERROR_DESCRIPTIONS,
    EMBEDDINGS_DESCRIPTION,
    EMBEDDINGS_REQUEST_EXAMPLES,
    EMBEDDINGS_RESPONSE_EXAMPLE,
    QUOTA_ERROR_DESCRIPTIONS,
    TAG_OPENAI,
    error_responses,
    json_request_body,
)
from app.api.request_body import log_dropped_fields, read_json_body
from app.limits import MAX_EMBEDDING_BODY_BYTES
from app.policies.models import ALLOWED_EMBEDDING_MODELS, validate_model
from app.policies.payloads import ALLOWED_EMBEDDING_FIELDS, sanitize_embedding_payload
from app.services.completions import create_embedding
from app.services.tracing import flush_traces

router = APIRouter()


@router.post(
    "/v1/embeddings",
    tags=[TAG_OPENAI],
    summary="Create embeddings (OpenAI)",
    description=EMBEDDINGS_DESCRIPTION,
    responses={
        200: {
            "description": "The embeddings, as OpenAI returns them.",
            "content": {"application/json": {"example": EMBEDDINGS_RESPONSE_EXAMPLE}},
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
        "requestBody": json_request_body(EMBEDDINGS_REQUEST_EXAMPLES),
    },
)
async def embeddings(
    request: Request,
    registration_number: str = Depends(require_embeddings_quota),
):
    """Forward an embeddings request to OpenAI on behalf of a student.

    This endpoint mirrors OpenAI's ``POST /v1/embeddings``, so the OpenAI SDK
    or LangChain's ``OpenAIEmbeddings`` can call it by changing only
    ``base_url``. Only the models in ALLOWED_EMBEDDING_MODELS are accepted,
    and every call is traced in Langfuse by the underlying client.

    Parameters
    ----------
    request : Request
        The incoming request. Its JSON body is expected to match the OpenAI
        embeddings request schema (model, input, dimensions...).
    registration_number : str
        The student whose embeddings quota was consumed by
        `require_embeddings_quota`.

    Returns
    -------
    JSONResponse
        The embeddings response, as OpenAI returns it.
    """
    body = await read_json_body(request, MAX_EMBEDDING_BODY_BYTES)
    log_dropped_fields("/v1/embeddings", body, ALLOWED_EMBEDDING_FIELDS)
    payload = sanitize_embedding_payload(body)
    validate_model(payload.get("model"), ALLOWED_EMBEDDING_MODELS)

    result = await create_embedding(payload, registration_number)
    return JSONResponse(content=result, background=BackgroundTask(flush_traces))
