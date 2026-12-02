import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.error_handlers import HTTP_STATUS_BY_ERROR, register_error_handlers
from app.errors import (
    AccessDeniedError,
    AuthenticationError,
    InvalidRequestError,
    ProxyError,
    QuotaExceededError,
    RequestTooLargeError,
)

ERROR_CASES = [
    (InvalidRequestError, 400),
    (AuthenticationError, 401),
    (AccessDeniedError, 403),
    (RequestTooLargeError, 413),
    (QuotaExceededError, 429),
]


def build_application(error_type):
    """Build a tiny application whose only route raises `error_type`.

    Parameters
    ----------
    error_type : type[ProxyError]
        The domain error the route raises.

    Returns
    -------
    FastAPI
        An application with the proxy error handler registered.
    """
    application = FastAPI()
    register_error_handlers(application)

    @application.get("/boom")
    async def boom():
        raise error_type("the message")

    return application


@pytest.mark.parametrize(("error_type", "status_code"), ERROR_CASES)
def test_domain_error_becomes_http_response_with_its_status(error_type, status_code):
    client = TestClient(build_application(error_type))

    response = client.get("/boom")

    assert response.status_code == status_code
    assert response.json() == {"detail": "the message"}


def test_every_domain_error_has_a_status_code():
    assert set(HTTP_STATUS_BY_ERROR) == {error_type for error_type, _ in ERROR_CASES}
    assert ProxyError not in HTTP_STATUS_BY_ERROR
