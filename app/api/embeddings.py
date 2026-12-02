"""Embeddings route: POST /v1/embeddings."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse
from langfuse import propagate_attributes

from app.api.request_body import read_json_body
from app.limits import MAX_EMBEDDING_BODY_BYTES
from app.policies.models import ALLOWED_EMBEDDING_MODELS, validate_model
from app.policies.payloads import sanitize_embedding_payload
from app.rate_limit.service import enforce_embedding_rate_limit
from app.services.openai_client import openai_client

router = APIRouter()


@router.post("/v1/embeddings")
async def embeddings(
    request: Request,
    registration_number: str = Depends(enforce_embedding_rate_limit),
):
    """Forward an embeddings request to OpenAI on behalf of a student.

    This endpoint mirrors OpenAI's ``POST /v1/embeddings``, so the OpenAI SDK
    or LangChain's ``OpenAIEmbeddings`` can call it by changing only
    ``base_url``. Only the models in `ALLOWED_EMBEDDING_MODELS` are accepted,
    and every call is traced in Langfuse by the underlying client.

    Parameters
    ----------
    request:
        The incoming FastAPI request. Its JSON body is expected to match the
        OpenAI embeddings request schema (model, input, dimensions...).

    Returns
    -------
    dict
        The embeddings response, as OpenAI returns it.

    Raises
    ------
    HTTPException
        401 if the bearer token is missing or invalid, 403 if the registration
        number is inactive or the model is not in `ALLOWED_EMBEDDING_MODELS`,
        429 if the rate limit was exceeded, 413 if the body is too large, or
        400 if the input breaks one of the limits.
    """
    payload = sanitize_embedding_payload(
        await read_json_body(request, MAX_EMBEDDING_BODY_BYTES)
    )

    validate_model(payload.get("model"), ALLOWED_EMBEDDING_MODELS)

    with propagate_attributes(user_id=registration_number):
        result = await openai_client.embeddings.create(
            **payload,
            metadata={"registration_number": registration_number},
        )
    return JSONResponse(content=result.model_dump())
