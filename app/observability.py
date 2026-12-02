"""Structured JSON logs for monitoring the proxy, for example in Vercel.

Each log line is one JSON object with a timestamp, a level, an ``event``
name and the fields of that event. Vercel keeps what the function writes to
stdout, so the events can be searched in the project's function logs.

Logs never carry API keys, bearer tokens, prompts or completion text. The
only student identifier written is the registration number, which the proxy
already sends to Langfuse as the trace ``user_id``.
"""

import json
import logging
import os
import sys
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Awaitable, Callable

from fastapi import Request
from fastapi.responses import Response

LOGGER_NAME = "pgl_proxy"
DEFAULT_LOG_LEVEL = "INFO"
HANDLER_MARK = "_pgl_proxy_handler"

logger = logging.getLogger(LOGGER_NAME)


def resolve_log_level(level_name: str) -> int:
    """Turn a level name such as "warning" into a logging level.

    Parameters
    ----------
    level_name : str
        The level name, in any letter case. Unknown names are not an error.

    Returns
    -------
    int
        The matching logging level, or INFO when the name is unknown.

    Example
    -------
    >>> resolve_log_level("warning") == logging.WARNING
    True
    >>> resolve_log_level("verbose") == logging.INFO
    True
    """
    level = logging.getLevelName(level_name.strip().upper())
    return level if isinstance(level, int) else logging.INFO


def configure_logging(environ: Mapping[str, str] | None = None) -> None:
    """Send the proxy's events to stdout as JSON, at the level of LOG_LEVEL.

    Calling it again replaces the handler it installed before, so the events
    are never printed twice.

    Parameters
    ----------
    environ : Mapping[str, str] | None
        Variables to read. None uses ``os.environ``. LOG_LEVEL selects the
        level and defaults to INFO.

    Example
    -------
    >>> configure_logging({"LOG_LEVEL": "WARNING"})
    """
    variables = os.environ if environ is None else environ
    logger.setLevel(resolve_log_level(variables.get("LOG_LEVEL", DEFAULT_LOG_LEVEL)))
    for handler in list(logger.handlers):
        if getattr(handler, HANDLER_MARK, False):
            logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    setattr(handler, HANDLER_MARK, True)
    logger.addHandler(handler)


def elapsed_ms(started: float) -> float:
    """Return the milliseconds elapsed since `started`.

    Parameters
    ----------
    started : float
        A value returned by ``time.perf_counter()``.

    Returns
    -------
    float
        Elapsed time in milliseconds, rounded to one decimal place.
    """
    return round((time.perf_counter() - started) * 1000, 1)


def log_event(
    event: str,
    level: int = logging.INFO,
    **fields: object,
) -> None:
    """Write one structured event to the proxy log.

    Parameters
    ----------
    event : str
        Name of the event, such as ``quota.exceeded``.
    level : int
        Logging level of the event. Defaults to INFO.
    **fields : object
        Data of the event. Values are converted to text when they are not
        JSON types, so pass only identifiers, counts, durations and names.

    Example
    -------
    >>> log_event("model.obsolete", logging.WARNING, model="gpt-4o-mini")
    """
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "level": logging.getLevelName(level),
        "event": event,
        **fields,
    }
    logger.log(level, json.dumps(record, default=str, ensure_ascii=False))


async def log_requests(
    request: Request,
    call_next: Callable[[Request], Awaitable[Response]],
) -> Response:
    """Log every HTTP request with its method, path, status and duration.

    The query string is not logged, so tokens or other values sent in it
    never reach the logs. Responses with a 5xx status are logged at ERROR.

    Parameters
    ----------
    request : Request
        The incoming request.
    call_next : Callable[[Request], Awaitable[Response]]
        Passes the request to the next handler and returns its response.

    Returns
    -------
    Response
        The response produced by the application, unchanged.
    """
    started = time.perf_counter()
    response = await call_next(request)
    status_code = response.status_code
    log_event(
        "request.completed",
        logging.ERROR if status_code >= 500 else logging.INFO,
        method=request.method,
        path=request.url.path,
        status_code=status_code,
        duration_ms=elapsed_ms(started),
    )
    return response
