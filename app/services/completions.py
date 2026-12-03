"""Forward requests to OpenAI on behalf of a student, traced in Langfuse.

Every call goes through the shared Langfuse-instrumented client, and the
student's registration number is attached to the trace as its `user_id`.
Each call also writes a ``completion.succeeded`` or ``completion.failed``
event to the proxy log. The events carry the model, the duration and the
token usage, never the prompt or the completion text.
"""

import asyncio
import logging
import time
from typing import Optional

from langfuse import propagate_attributes
from openai import APIError

from app.observability import elapsed_ms, log_event
from app.services.openai_client import openai_client
from app.services.tracing import flush_traces


def log_completion_success(
    kind: str,
    payload: dict,
    registration_number: str,
    started: float,
    *,
    usage: Optional[dict] = None,
    stream: bool = False,
) -> None:
    """Write a ``completion.succeeded`` event.

    Parameters
    ----------
    kind : str
        The call made, such as ``chat`` or ``embeddings``.
    payload : dict
        The sanitized request body. Only its model name is logged.
    registration_number : str
        The student who made the call.
    started : float
        The ``time.perf_counter()`` value taken when the call started.
    usage : Optional[dict]
        Token usage as OpenAI reports it, or None when it is not known.
    stream : bool
        Whether the response was streamed.
    """
    log_event(
        "completion.succeeded",
        kind=kind,
        model=payload.get("model"),
        registration_number=registration_number,
        stream=stream,
        duration_ms=elapsed_ms(started),
        usage=usage,
    )


def log_completion_failure(
    kind: str,
    payload: dict,
    registration_number: str,
    started: float,
    error: Exception,
) -> None:
    """Write a ``completion.failed`` event for an error returned by a provider.

    Parameters
    ----------
    kind : str
        The call made, such as ``chat``, ``embeddings`` or ``messages``.
    payload : dict
        The sanitized request body. Only its model name is logged.
    registration_number : str
        The student who made the call.
    started : float
        The ``time.perf_counter()`` value taken when the call started.
    error : Exception
        The error raised by the OpenAI or Anthropic SDK. Only its type and
        HTTP status are logged, never its message or the request that caused it.
    """
    log_event(
        "completion.failed",
        logging.ERROR,
        kind=kind,
        model=payload.get("model"),
        registration_number=registration_number,
        error=type(error).__name__,
        status_code=getattr(error, "status_code", None),
        duration_ms=elapsed_ms(started),
    )


async def create_chat_completion(payload: dict, registration_number: str) -> dict:
    """Ask OpenAI for a chat completion that is not streamed.

    Parameters
    ----------
    payload : dict
        The sanitized chat completions request body.
    registration_number : str
        The requesting student, attached to the Langfuse trace.

    Returns
    -------
    dict
        The completion, as OpenAI returns it.

    Raises
    ------
    APIError
        If OpenAI rejects the call. The failure is logged before it is raised.
    """
    started = time.perf_counter()
    try:
        with propagate_attributes(user_id=registration_number):
            completion = await openai_client.chat.completions.create(
                **payload,
                metadata={"registration_number": registration_number},
            )
    except APIError as error:
        await asyncio.to_thread(flush_traces)
        log_completion_failure("chat", payload, registration_number, started, error)
        raise
    result = completion.model_dump()
    log_completion_success(
        "chat", payload, registration_number, started, usage=result.get("usage")
    )
    return result


async def stream_chat_completion(payload: dict, registration_number: str):
    """Relay a streaming chat completion from OpenAI chunk by chunk.

    Parameters
    ----------
    payload : dict
        The sanitized request body, with ``stream`` already set to ``true``.
    registration_number : str
        The requesting student, attached to the Langfuse trace.

    Yields
    ------
    bytes
        Each chunk formatted as a server-sent event, in the same shape
        OpenAI's own streaming API produces, ending with ``[DONE]``.

    Raises
    ------
    APIError
        If OpenAI fails while the stream is open. The failure is logged
        before it is raised.
    """
    started = time.perf_counter()
    try:
        with propagate_attributes(user_id=registration_number):
            stream = await openai_client.chat.completions.create(
                **payload,
                metadata={"registration_number": registration_number},
            )
            async for chunk in stream:
                yield f"data: {chunk.model_dump_json()}\n\n".encode("utf-8")
    except APIError as error:
        await asyncio.to_thread(flush_traces)
        log_completion_failure("chat", payload, registration_number, started, error)
        raise
    log_completion_success("chat", payload, registration_number, started, stream=True)
    yield b"data: [DONE]\n\n"


async def create_embedding(payload: dict, registration_number: str) -> dict:
    """Ask OpenAI for embeddings on behalf of a student.

    Parameters
    ----------
    payload : dict
        The sanitized embeddings request body.
    registration_number : str
        The requesting student, attached to the Langfuse trace.

    Returns
    -------
    dict
        The embeddings response, as OpenAI returns it.

    Raises
    ------
    APIError
        If OpenAI rejects the call. The failure is logged before it is raised.
    """
    started = time.perf_counter()
    try:
        with propagate_attributes(user_id=registration_number):
            result = await openai_client.embeddings.create(
                **payload,
                metadata={"registration_number": registration_number},
            )
    except APIError as error:
        await asyncio.to_thread(flush_traces)
        log_completion_failure("embeddings", payload, registration_number, started, error)
        raise
    response = result.model_dump()
    log_completion_success(
        "embeddings", payload, registration_number, started, usage=response.get("usage")
    )
    return response
