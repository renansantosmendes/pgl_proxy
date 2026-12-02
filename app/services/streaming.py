"""Relay streaming chat completions from OpenAI to the student."""

from langfuse import propagate_attributes

from app.services.openai_client import openai_client


async def stream_chat_completion(payload: dict, registration_number: str):
    """Relay a streaming chat completion from OpenAI chunk by chunk.

    Parameters
    ----------
    payload:
        The JSON body of the original student request, forwarded as-is
        (with ``stream`` already set to ``true``) to the OpenAI SDK.
    registration_number:
        The requesting student's registration number, attached to the
        Langfuse trace so usage can be attributed to them.

    Yields
    ------
    bytes
        Each chunk formatted as a server-sent event, in the same shape
        OpenAI's own streaming API produces, so the student's client can
        parse it the way it expects.
    """
    with propagate_attributes(user_id=registration_number):
        stream = await openai_client.chat.completions.create(
            **payload,
            metadata={"registration_number": registration_number},
        )
        async for chunk in stream:
            yield f"data: {chunk.model_dump_json()}\n\n".encode("utf-8")
    yield b"data: [DONE]\n\n"
