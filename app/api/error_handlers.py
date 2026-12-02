"""Translate the domain errors of the proxy into HTTP responses.

This is the only place that knows the status codes. The services raise
plain domain errors, and this module turns them into ``{"detail": ...}``
responses with the status code of each error type.
"""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.errors import (
    AccessDeniedError,
    AuthenticationError,
    InvalidRequestError,
    ProxyError,
    QuotaExceededError,
    RequestTooLargeError,
)
from app.observability import log_event

HTTP_STATUS_BY_ERROR: dict[type[ProxyError], int] = {
    InvalidRequestError: 400,
    AuthenticationError: 401,
    AccessDeniedError: 403,
    RequestTooLargeError: 413,
    QuotaExceededError: 429,
}


async def handle_proxy_error(request: Request, error: ProxyError) -> JSONResponse:
    """Turn a domain error into a JSON response and log the rejection.

    Parameters
    ----------
    request : Request
        The request that raised the error, used for the log event.
    error : ProxyError
        The domain error raised by a policy, service or dependency.

    Returns
    -------
    JSONResponse
        A response with the status code of the error type and a body
        ``{"detail": <message>}``. Unknown subtypes fall back to 500.
    """
    status_code = HTTP_STATUS_BY_ERROR.get(type(error), 500)
    log_event(
        "request.rejected",
        logging.WARNING,
        error=type(error).__name__,
        status_code=status_code,
        method=request.method,
        path=request.url.path,
        detail=str(error),
    )
    return JSONResponse(status_code=status_code, content={"detail": str(error)})


def register_error_handlers(application: FastAPI) -> None:
    """Register the domain error handler on the FastAPI application.

    Parameters
    ----------
    application : FastAPI
        The application that will turn domain errors into responses.

    Example
    -------
    >>> from fastapi import FastAPI
    >>> register_error_handlers(FastAPI())
    """
    application.add_exception_handler(ProxyError, handle_proxy_error)
