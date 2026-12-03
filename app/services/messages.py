"""Forward Messages API requests to Anthropic on behalf of a student.

The proxy speaks the native Anthropic Messages protocol, so LangChain's
``ChatAnthropic`` can use it by changing only its base URL and key. Every
call is traced in Langfuse as a generation under the student's `user_id`.
Each call also writes a ``completion.succeeded`` or ``completion.failed``
event to the proxy log, without the prompt or the completion text.
"""

import asyncio
import inspect
import json
import time
from collections.abc import AsyncIterator

from anthropic import APIError
from anthropic.resources.messages import AsyncMessages
from langfuse import get_client, propagate_attributes

from app.services.anthropic_client import anthropic_client
from app.services.completions import log_completion_failure, log_completion_success
from app.services.tracing import flush_traces

MESSAGES_KIND = "messages"
COUNT_TOKENS_KIND = "count_tokens"

SDK_NAMED_ARGUMENTS: frozenset[str] = frozenset(
    inspect.signature(AsyncMessages.create).parameters
) - {"self", "extra_headers", "extra_query", "extra_body", "timeout"}


def split_request(payload: dict) -> dict:
    """Split a request body into SDK arguments and fields sent as extra body.

    The Anthropic SDK accepts only some fields as named arguments. Others,
    such as ``temperature``, ``top_p`` and ``top_k``, are part of the API but
    not of this SDK version, so they go in ``extra_body``. That sends them as
    top-level fields of the JSON body, which is what the API expects.

    Parameters
    ----------
    payload : dict
        The sanitized request body.

    Returns
    -------
    dict
        Keyword arguments for ``messages.create``, with an ``extra_body`` key
        only when some field needs it.

    Example
    -------
    >>> split_request({"model": "claude-haiku-5-5", "temperature": 0.2})
    {'model': 'claude-haiku-5-5', 'extra_body': {'temperature': 0.2}}
    """
    named = {key: value for key, value in payload.items() if key in SDK_NAMED_ARGUMENTS}
    extra = {key: value for key, value in payload.items() if key not in SDK_NAMED_ARGUMENTS}
    if extra:
        named["extra_body"] = extra
    return named


def start_generation(payload: dict):
    """Open a Langfuse generation for one Messages request.

    Parameters
    ----------
    payload : dict
        The sanitized request body. Its model, messages and token cap are
        recorded on the generation.

    Returns
    -------
    contextmanager
        A context manager that yields the Langfuse generation.
    """
    return get_client().start_as_current_observation(
        as_type="generation",
        name="anthropic.messages",
        model=payload.get("model"),
        input=payload.get("messages"),
        model_parameters={"max_tokens": payload.get("max_tokens")},
    )


def usage_details(usage: dict | None) -> dict | None:
    """Convert Anthropic token usage into the shape Langfuse expects.

    Parameters
    ----------
    usage : dict | None
        The ``usage`` object of a Messages response, or None.

    Returns
    -------
    dict | None
        Input and output token counts, or None when no usage is known.

    Example
    -------
    >>> usage_details({"input_tokens": 12, "output_tokens": 5})
    {'input': 12, 'output': 5}
    """
    if not usage:
        return None
    return {
        "input": usage.get("input_tokens", 0),
        "output": usage.get("output_tokens", 0),
    }


def collect_stream_event(event: dict, text_parts: list, usage: dict) -> None:
    """Keep the text and the usage of one streamed event for the trace.

    Parameters
    ----------
    event : dict
        One server-sent event, parsed into a dict.
    text_parts : list
        Text deltas collected so far. The event's text is appended in place.
    usage : dict
        Usage collected so far. The event's usage is merged in place.
    """
    kind = event.get("type")
    if kind == "content_block_delta":
        delta = event.get("delta", {})
        if delta.get("type") == "text_delta":
            text_parts.append(delta.get("text", ""))
    elif kind == "message_start":
        usage.update(event.get("message", {}).get("usage", {}))
    elif kind == "message_delta":
        usage.update(event.get("usage", {}))


async def create_message(payload: dict, registration_number: str) -> dict:
    """Ask Anthropic for a Messages response that is not streamed.

    Parameters
    ----------
    payload : dict
        The sanitized Messages request body.
    registration_number : str
        The requesting student, attached to the Langfuse trace and sent to
        Anthropic as ``metadata.user_id``.

    Returns
    -------
    dict
        The Messages response, as Anthropic returns it.

    Raises
    ------
    APIError
        If Anthropic rejects the call. The failure is logged before it is raised.
    """
    started = time.perf_counter()
    try:
        with propagate_attributes(user_id=registration_number):
            with start_generation(payload) as generation:
                message = await anthropic_client.messages.create(
                    **split_request(payload),
                    metadata={"user_id": registration_number},
                )
                response = message.model_dump(mode="json")
                generation.update(
                    output=response.get("content"),
                    usage_details=usage_details(response.get("usage")),
                )
    except APIError as error:
        await asyncio.to_thread(flush_traces)
        log_completion_failure(MESSAGES_KIND, payload, registration_number, started, error)
        raise
    log_completion_success(
        MESSAGES_KIND, payload, registration_number, started, usage=response.get("usage")
    )
    return response


async def stream_message(payload: dict, registration_number: str) -> AsyncIterator[bytes]:
    """Relay a streamed Messages response, event by event.

    Each event is written in the Anthropic format: an ``event:`` line with the
    event type, then a ``data:`` line with the JSON of the event.

    Parameters
    ----------
    payload : dict
        The sanitized request body, with ``stream`` set to true.
    registration_number : str
        The requesting student, attached to the Langfuse trace and sent to
        Anthropic as ``metadata.user_id``.

    Yields
    ------
    bytes
        One server-sent event per chunk, in Anthropic's own format.

    Raises
    ------
    APIError
        If Anthropic fails while the stream is open. The failure is logged
        before it is raised.
    """
    started = time.perf_counter()
    text_parts: list[str] = []
    usage: dict = {}
    try:
        with propagate_attributes(user_id=registration_number):
            with start_generation(payload) as generation:
                stream = await anthropic_client.messages.create(
                    **split_request(payload),
                    metadata={"user_id": registration_number},
                )
                async for event in stream:
                    event_dict = event.model_dump(mode="json")
                    collect_stream_event(event_dict, text_parts, usage)
                    yield (
                        f"event: {event_dict['type']}\n"
                        f"data: {json.dumps(event_dict)}\n\n"
                    ).encode("utf-8")
                generation.update(
                    output="".join(text_parts),
                    usage_details=usage_details(usage),
                )
    except APIError as error:
        await asyncio.to_thread(flush_traces)
        log_completion_failure(MESSAGES_KIND, payload, registration_number, started, error)
        raise
    log_completion_success(
        MESSAGES_KIND, payload, registration_number, started, usage=usage or None, stream=True
    )


async def count_message_tokens(payload: dict, registration_number: str) -> dict:
    """Ask Anthropic how many input tokens a Messages request would use.

    Nothing is generated, so no Langfuse generation is opened. The call is
    still logged, with the same events as the other Anthropic calls.

    Parameters
    ----------
    payload : dict
        The sanitized token counting request body.
    registration_number : str
        The requesting student, used in the log events.

    Returns
    -------
    dict
        The count, as Anthropic returns it, for example ``{"input_tokens": 14}``.

    Raises
    ------
    APIError
        If Anthropic rejects the call. The failure is logged before it is raised.
    """
    started = time.perf_counter()
    try:
        result = await anthropic_client.messages.count_tokens(**payload)
    except APIError as error:
        await asyncio.to_thread(flush_traces)
        log_completion_failure(COUNT_TOKENS_KIND, payload, registration_number, started, error)
        raise
    response = result.model_dump(mode="json")
    log_completion_success(COUNT_TOKENS_KIND, payload, registration_number, started)
    return response
