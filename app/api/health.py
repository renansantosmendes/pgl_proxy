"""Liveness route: GET /health."""

from fastapi import APIRouter

from app.api.openapi import HEALTH_DESCRIPTION, HEALTH_RESPONSE_EXAMPLE, TAG_HEALTH
from app.api.schemas import HealthResponse

router = APIRouter()


@router.get(
    "/health",
    tags=[TAG_HEALTH],
    summary="Liveness check",
    description=HEALTH_DESCRIPTION,
    response_model=HealthResponse,
    responses={
        200: {
            "description": "The server is running.",
            "content": {"application/json": {"example": HEALTH_RESPONSE_EXAMPLE}},
        },
    },
)
async def health() -> dict[str, str]:
    """Simple liveness check endpoint.

    Returns
    -------
    dict[str, str]
        ``{"status": "ok"}`` if the server is up and able to respond.
    """
    return {"status": "ok"}
