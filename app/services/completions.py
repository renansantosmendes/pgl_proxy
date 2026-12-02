"""Forward requests to OpenAI on behalf of a student, traced in Langfuse.

Every call goes through the shared Langfuse-instrumented client, and the
student's registration number is attached to the trace as its `user_id`.
"""

from langfuse import propagate_attributes

from app.services.openai_client import openai_client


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
    """
    with propagate_attributes(user_id=registration_number):
        completion = await openai_client.chat.completions.create(
            **payload,
            metadata={"registration_number": registration_number},
        )
    return completion.model_dump()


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
    """
    with propagate_attributes(user_id=registration_number):
        stream = await openai_client.chat.completions.create(
            **payload,
            metadata={"registration_number": registration_number},
        )
        async for chunk in stream:
            yield f"data: {chunk.model_dump_json()}\n\n".encode("utf-8")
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
    """
    with propagate_attributes(user_id=registration_number):
        result = await openai_client.embeddings.create(
            **payload,
            metadata={"registration_number": registration_number},
        )
    return result.model_dump()
