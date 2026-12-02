"""OpenAPI documentation shared by the routes and the application.

Everything the Swagger UI (``/docs``) and the schema (``/openapi.json``) show
beyond the route signatures lives here: tags, the application description,
the security schemes, request and response examples, and the error responses
of each operation. Keeping it in one module means the wording and the examples
stay consistent across endpoints.
"""

from typing import Any

from app.api.schemas import ErrorDetail

TAG_HEALTH = "Health"
TAG_OPENAI = "OpenAI protocol"
TAG_ANTHROPIC = "Anthropic protocol"

OPENAPI_TAGS: list[dict[str, Any]] = [
    {
        "name": TAG_HEALTH,
        "description": "Liveness check. Does not require authentication.",
    },
    {
        "name": TAG_OPENAI,
        "description": (
            "OpenAI-compatible endpoints. Use them with `ChatOpenAI`, "
            "`OpenAIEmbeddings` or the OpenAI SDK, with the base URL set to "
            "`<proxy>/v1`. Send the student's token as `Authorization: Bearer`."
        ),
    },
    {
        "name": TAG_ANTHROPIC,
        "description": (
            "Anthropic-compatible endpoint. Use it with `ChatAnthropic` or the "
            "Anthropic SDK, with the base URL set to `<proxy>` (no `/v1`). Send "
            "the student's token as `x-api-key`."
        ),
    },
]

APP_VERSION = "1.0.0"

APP_DESCRIPTION = """
Gateway between students' AI clients and the LLM providers behind them.

Students point their client at this proxy and use their **pgl_auth token** as
the API key. The proxy keeps the provider keys on the server, so they are never
exposed to students.

## Authentication

Every endpoint except `GET /health` needs a token. Two headers are accepted:

- `Authorization: Bearer <token>`, used by the OpenAI SDK and `ChatOpenAI`.
- `x-api-key: <token>`, used by the Anthropic SDK and `ChatAnthropic`.

Click **Authorize** above to set either one. The token is a short-lived JWT
issued by `pgl_auth_server`. The proxy checks its signature and expiry, and then
checks that the registration number inside it is still enrolled and active.

## Quotas

Each student has a fixed-window budget:

| Budget | Used by | Limit |
| --- | --- | --- |
| Chat | `/v1/chat/completions`, `/v1/messages` | 20 requests per 60 seconds |
| Embeddings | `/v1/embeddings` | 300 requests per 60 seconds |

A request over the budget returns `429`.

## Errors

Errors use one shape: `{"detail": "<reason>"}`.

| Status | Meaning |
| --- | --- |
| `400` | The body is invalid, or a field breaks a limit (for example `max_tokens`). |
| `401` | The token is missing, malformed, invalid or expired. |
| `403` | The registration number is inactive, or the model is not allowed. |
| `413` | The request body is too large. |
| `429` | The student has used up the budget for the current window. |

## Logs and monitoring

Every call is traced in Langfuse, tagged with the student's registration number.
The proxy also writes structured JSON log events, which Vercel keeps in the
function logs.
"""

BEARER_SCHEME_DESCRIPTION = (
    "The student's pgl_auth token, sent as `Authorization: Bearer <token>`. "
    "Used by the OpenAI SDK and `ChatOpenAI`."
)

API_KEY_SCHEME_DESCRIPTION = (
    "The student's pgl_auth token, sent in the `x-api-key` header. Used by the "
    "Anthropic SDK and `ChatAnthropic`."
)

CHAT_DESCRIPTION = """
Create a chat completion through OpenAI, on behalf of the authenticated student.

The body follows OpenAI's Chat Completions schema. Only the fields listed in
the request schema are forwarded, and any other field is dropped. `max_tokens`
or `max_completion_tokens` above 2048, and `n` above 1, are rejected with `400`.

Set `"stream": true` to receive a server-sent events stream in OpenAI's format,
ending with `data: [DONE]`.

Only the models in the proxy's allowlist are accepted. The chat quota is
shared with `POST /v1/messages`.
"""

EMBEDDINGS_DESCRIPTION = """
Create embeddings through OpenAI, on behalf of the authenticated student.

The body follows OpenAI's Embeddings schema. `input` is one text, a list of
texts, or a list of token arrays (the form LangChain's `OpenAIEmbeddings` sends by
default). Limits per request: 2048 inputs, 300,000 characters for texts, and
300,000 tokens for token arrays, with at most 8191 tokens per input. `dimensions`
must be between 1 and 1536. The request body can be up to 2 MiB.

This endpoint has its own quota, separate from the chat quota.
"""

MESSAGES_DESCRIPTION = """
Create a message through Anthropic, on behalf of the authenticated student.

The body follows Anthropic's Messages schema. `model` and `max_tokens` are
required, and `max_tokens` must be between 1 and 2048. The proxy sets
`metadata.user_id` to the student's registration number, and it ignores any
`metadata` the student sends.

Set `"stream": true` to receive Anthropic's server-sent events, unchanged, with an
`event:` line and a `data:` line for each event.

The chat quota is shared with `POST /v1/chat/completions`.
"""

HEALTH_DESCRIPTION = "Returns `ok` when the server is running. It does not need a token."

CHAT_REQUEST_EXAMPLES: dict[str, Any] = {
    "simple": {
        "summary": "Simple question",
        "value": {
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": "What is a reverse proxy?"},
            ],
            "max_tokens": 200,
        },
    },
    "streaming": {
        "summary": "Streamed answer",
        "value": {
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Write a haiku about Python."}],
            "stream": True,
        },
    },
}

CHAT_RESPONSE_EXAMPLE: dict[str, Any] = {
    "id": "chatcmpl-example",
    "object": "chat.completion",
    "created": 1767225600,
    "model": "gpt-4o-mini",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "A reverse proxy forwards client requests to backend servers.",
            },
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 18, "completion_tokens": 12, "total_tokens": 30},
}

CHAT_STREAM_EXAMPLE = (
    'data: {"id": "chatcmpl-example", "object": "chat.completion.chunk", '
    '"choices": [{"index": 0, "delta": {"content": "Code"}}]}\n\n'
    "data: [DONE]\n\n"
)

EMBEDDINGS_REQUEST_EXAMPLES: dict[str, Any] = {
    "single": {
        "summary": "One text",
        "value": {"model": "text-embedding-3-small", "input": "Reverse proxies explained."},
    },
    "batch": {
        "summary": "Several texts",
        "value": {
            "model": "text-embedding-3-small",
            "input": ["First document.", "Second document."],
            "dimensions": 512,
        },
    },
}

EMBEDDINGS_RESPONSE_EXAMPLE: dict[str, Any] = {
    "object": "list",
    "model": "text-embedding-3-small",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.0123, -0.0456, 0.0789]}],
    "usage": {"prompt_tokens": 5, "total_tokens": 5},
}

MESSAGES_REQUEST_EXAMPLES: dict[str, Any] = {
    "simple": {
        "summary": "Simple question",
        "value": {
            "model": "claude-haiku-5-5",
            "max_tokens": 512,
            "messages": [{"role": "user", "content": "Explain what a reverse proxy is."}],
        },
    },
    "with_system": {
        "summary": "With a system prompt",
        "value": {
            "model": "claude-haiku-5-5",
            "max_tokens": 256,
            "system": "Answer in one short paragraph.",
            "messages": [{"role": "user", "content": "Why do API gateways exist?"}],
        },
    },
    "streaming": {
        "summary": "Streamed answer",
        "value": {
            "model": "claude-haiku-5-5",
            "max_tokens": 256,
            "stream": True,
            "messages": [{"role": "user", "content": "Write a haiku about Python."}],
        },
    },
}

MESSAGES_RESPONSE_EXAMPLE: dict[str, Any] = {
    "id": "msg_example",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "A reverse proxy sits in front of servers."}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 14, "output_tokens": 11},
}

MESSAGES_STREAM_EXAMPLE = (
    "event: message_start\n"
    'data: {"type": "message_start", "message": {"id": "msg_example", "usage": '
    '{"input_tokens": 14, "output_tokens": 1}}}\n\n'
    "event: content_block_delta\n"
    'data: {"type": "content_block_delta", "index": 0, "delta": '
    '{"type": "text_delta", "text": "Code"}}\n\n'
    "event: message_stop\n"
    'data: {"type": "message_stop"}\n\n'
)

HEALTH_RESPONSE_EXAMPLE: dict[str, Any] = {"status": "ok"}

COUNT_TOKENS_DESCRIPTION = """
Count the input tokens of a Messages request with Anthropic, without generating
any text. LangChain uses this endpoint for `get_num_tokens_from_messages`, for
example to trim a conversation to a token budget.

The body accepts `model`, `messages`, `system`, `tools`, `tool_choice` and
`thinking`. `max_tokens` is not used. The call shares the chat quota with
`POST /v1/messages`.
"""

COUNT_TOKENS_REQUEST_EXAMPLES: dict[str, Any] = {
    "simple": {
        "summary": "Count a short conversation",
        "value": {
            "model": "claude-haiku-5-5",
            "messages": [{"role": "user", "content": "Explain what a reverse proxy is."}],
        },
    },
}

COUNT_TOKENS_RESPONSE_EXAMPLE: dict[str, Any] = {"input_tokens": 14}


def json_request_body(examples: dict[str, Any]) -> dict[str, Any]:
    """Describe a JSON request body and its examples for the OpenAPI schema.

    Parameters
    ----------
    examples : dict[str, Any]
        Named examples, each with a ``summary`` and a ``value``.

    Returns
    -------
    dict[str, Any]
        A ``requestBody`` object to pass through ``openapi_extra``.
    """
    return {
        "required": True,
        "content": {
            "application/json": {
                "schema": {"type": "object"},
                "examples": examples,
            }
        },
    }


def error_responses(descriptions: dict[int, str]) -> dict[int, dict[str, Any]]:
    """Build the error entries of an operation's ``responses``.

    Parameters
    ----------
    descriptions : dict[int, str]
        Status code mapped to what it means for this operation.

    Returns
    -------
    dict[int, dict[str, Any]]
        Response entries that use the ``ErrorDetail`` model as their body.
    """
    return {
        status_code: {"model": ErrorDetail, "description": description}
        for status_code, description in descriptions.items()
    }


AUTH_ERROR_DESCRIPTIONS: dict[int, str] = {
    401: "The token is missing, malformed, invalid or expired.",
    403: "The registration number is inactive, or the model is not allowed.",
}

QUOTA_ERROR_DESCRIPTIONS: dict[int, str] = {
    429: "The student has used up the request budget for the current window.",
}

BODY_ERROR_DESCRIPTIONS: dict[int, str] = {
    400: "The body is invalid, or a field breaks one of the limits.",
    413: "The request body is larger than the allowed size.",
}
