"""
PGL LLM Proxy.

A FastAPI gateway that sits between students' AI clients (LangChain, the OpenAI
SDK, the Anthropic SDK) and the LLM providers behind them. The provider keys
live only on this server, so they are never exposed to students. Every provider
call is traced in Langfuse for monitoring (cost, latency, prompts, completions,
errors).

Endpoints
---------
- ``POST /v1/chat/completions`` and ``POST /v1/embeddings``: the OpenAI protocol.
- ``POST /v1/messages``: the Anthropic Messages protocol.
- ``GET /health``: liveness check.

How it works
------------
1. Students configure their client to point at this proxy and use their
   pgl_auth token as the API key. The OpenAI SDK sends the token in an
   ``Authorization: Bearer`` header, and the Anthropic SDK sends it in
   ``x-api-key``.
2. This server validates the requested model against the allowlist of its
   provider, then uses the REAL provider key (read from an environment
   variable) to call the provider.
3. The real keys live only on this server and are never sent to, or seen by,
   student code.
4. Every call is automatically traced in Langfuse: prompts, completions,
   token usage, latency, and errors. Each trace is tagged with the
   student's registration number as the trace's `user_id` (via
   `langfuse.propagate_attributes`), so usage in the Langfuse dashboard can
   be filtered/grouped per student.

Authentication
--------------
Students authenticate with a short-lived JWT, passed as the `api_key` in
their OpenAI/LangChain client (`ChatOpenAI(api_key=token)`). The SDK sends
it as `Authorization: Bearer <token>`. This server never sees a student's
password: the token is obtained separately, by the student, from
`pgl_auth_server` (via the `pgl_auth` PyPI package or its `/api/login`
endpoint directly), which verifies registration_number/senha against
`pgl_auth.students` and signs a JWT (HS256, ``sub`` = registration_number,
4h TTL). This server only:

1. Verifies the token's signature and expiry using the same `JWT_SECRET_KEY`
   (must be configured identically on both services).
2. Re-checks that the registration number is still active in
   `pgl_proxy.students` on every request — a token can outlive a
   mid-window deactivation, so this is the defense-in-depth check against
   that.

See db/schema.sql and scripts/init_db.py to set up `pgl_proxy.students`, and
scripts/manage_students.py to manage which registration numbers are
enrolled/active (this repo only owns enrollment status, not credentials).

Running locally
----------------
    pip install -r requirements.txt
    export OPENAI_API_KEY="sk-..."
    export ANTHROPIC_API_KEY="sk-ant-..."
    export LANGFUSE_PUBLIC_KEY="pk-lf-..."
    export LANGFUSE_SECRET_KEY="sk-lf-..."
    export LANGFUSE_BASE_URL="https://cloud.langfuse.com"  # or your self-hosted URL
    export NEON_DATABASE_URL="postgresql://..."
    export JWT_SECRET_KEY="..."  # must match pgl_auth_server's JWT_SECRET_KEY
    python -m scripts.init_db  # once, to create the schema/table
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.chat import router as chat_router
from app.api.embeddings import router as embeddings_router
from app.api.error_handlers import register_error_handlers
from app.api.health import router as health_router
from app.api.messages import router as messages_router
from app.db import close_pool
from app.observability import configure_logging, log_requests


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Close the database pool when the application stops.

    Parameters
    ----------
    _app : FastAPI
        The application being served. Not used here.

    Yields
    ------
    None
        Control returns to the application while it runs.
    """
    yield
    await close_pool()


configure_logging()

app = FastAPI(
    title="PGL LLM Proxy",
    description=(
        "Gateway to LLM providers (OpenAI and Anthropic). It restricts which "
        "models students can use, enforces enrollment and per-student quotas, "
        "forwards requests with provider keys that are never exposed to student "
        "code, and traces every call in Langfuse for monitoring."
    ),
    lifespan=lifespan,
)
app.middleware("http")(log_requests)
register_error_handlers(app)
app.include_router(chat_router)
app.include_router(embeddings_router)
app.include_router(messages_router)
app.include_router(health_router)
