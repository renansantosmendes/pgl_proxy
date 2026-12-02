"""Langfuse-instrumented OpenAI client shared by every request.

The client is a drop-in replacement for the official ``openai`` SDK client:
every call made through it is traced in Langfuse (prompt, completion, token
usage, latency, errors). Langfuse reads its own credentials
(LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_HOST) from the environment.
"""

from langfuse.openai import AsyncOpenAI

from app.config import OPENAI_API_KEY

openai_client = AsyncOpenAI(api_key=OPENAI_API_KEY)
