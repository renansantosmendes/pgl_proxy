"""Response models used in the OpenAPI documentation (Swagger UI).

These models describe the bodies the proxy returns itself. Provider responses
(OpenAI and Anthropic) are passed through unchanged, so they are documented
with examples in ``app.api.openapi`` instead of with a model.
"""

from pydantic import BaseModel, ConfigDict, Field


class ErrorDetail(BaseModel):
    """Body returned with every 4xx error raised by the proxy.

    Attributes
    ----------
    detail : str
        Human-readable reason for the error. It never contains a token or a
        provider key.
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {"detail": "Rate limit exceeded: max 20 requests per 60s"},
        },
    )

    detail: str = Field(description="Human-readable reason for the error.")


class HealthResponse(BaseModel):
    """Body returned by the liveness check.

    Attributes
    ----------
    status : str
        ``"ok"`` when the server is running and able to answer requests.
    """

    model_config = ConfigDict(json_schema_extra={"example": {"status": "ok"}})

    status: str = Field(default="ok", description="``ok`` when the server is up.")
