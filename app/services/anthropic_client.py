"""Anthropic SDK client shared by every Messages API request.

Tracing of these calls is done with Langfuse generations in
``app.services.messages``, because the Langfuse package has no automatic
wrapper for the Anthropic SDK.
"""

from anthropic import AsyncAnthropic

from app.config import ANTHROPIC_API_KEY

anthropic_client = AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
