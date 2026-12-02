"""Embeddings route: POST /v1/embeddings."""

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from app.api.dependencies import require_embeddings_quota
from app.api.request_body import read_json_body
from app.limits import MAX_EMBEDDING_BODY_BYTES
from app.policies.models import ALLOWED_EMBEDDING_MODELS, validate_model
from app.policies.payloads import sanitize_embedding_payload
from app.services.completions import create_embedding

router = APIRouter()


@router.post("/v1/embeddings")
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
    payload = sanitize_embedding_payload(
        await read_json_body(request, MAX_EMBEDDING_BODY_BYTES)
    )
    validate_model(payload.get("model"), ALLOWED_EMBEDDING_MODELS)

    result = await create_embedding(payload, registration_number)
    return JSONResponse(content=result)
