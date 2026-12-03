![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-in_use-009688?logo=fastapi&logoColor=white) ![uvicorn](https://img.shields.io/badge/uvicorn-in_use-499848) ![OpenAI](https://img.shields.io/badge/OpenAI-in_use-412991?logo=openai&logoColor=white) ![Anthropic](https://img.shields.io/badge/Anthropic-in_use-D97757) ![Langfuse](https://img.shields.io/badge/Langfuse-in_use-000000) ![pytest](https://img.shields.io/badge/pytest-in_use-0A9EDC?logo=pytest&logoColor=white) ![Vercel](https://img.shields.io/badge/Vercel-deploy-000000?logo=vercel&logoColor=white) ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI-2088FF?logo=githubactions&logoColor=white)

<p align="center">
  <img src="docs/images/pgl-proxy-logo.png" alt="pgl-proxy logo: gateway for AI models, with chat, embeddings and messages" width="520">
</p>

# PGL LLM Proxy

A gateway between the AI clients students use (LangChain, the OpenAI SDK, the
Anthropic SDK) and the LLM providers behind them. Students point their clients at
the proxy and use their own token. The proxy holds the provider keys, decides which
students and which models are allowed, limits how much each student can spend, and
records every call.

It is generic by design. Today it speaks two protocols and two providers. New
providers and endpoints are added in the same layers, as described in
[Adding a provider or an endpoint](#adding-a-provider-or-an-endpoint).

## What the proxy provides

| Concern | How it is handled |
| --- | --- |
| Provider keys | Live only on the server, in environment variables. Students never receive them. |
| Identity | A short-lived JWT issued by [`pgl_auth_server`](https://pgl-auth-server.vercel.app), checked on every request. |
| Enrollment | The registration number must be active in the roster (`pgl_proxy.students`), checked on every request. |
| Model governance | Allowlists per provider and per protocol. Models that are obsolete still work, but are logged. |
| Cost control | Caps on output tokens, completions, body size and embedding batches, plus a per-student quota. |
| Observability | Every provider call is traced in [Langfuse](https://langfuse.com), and every decision is written as a JSON log event for Vercel. |

## Supported endpoints and providers

| Endpoint | Protocol | Provider | Client it serves | Token header |
| --- | --- | --- | --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions | OpenAI | `ChatOpenAI`, OpenAI SDK | `Authorization: Bearer` |
| `POST /v1/embeddings` | OpenAI Embeddings | OpenAI | `OpenAIEmbeddings`, OpenAI SDK | `Authorization: Bearer` |
| `POST /v1/messages` | Anthropic Messages | Anthropic | `ChatAnthropic`, Anthropic SDK | `x-api-key` (or `Authorization: Bearer`) |
| `POST /v1/messages/count_tokens` | Anthropic token counting | Anthropic | `ChatAnthropic` (`get_num_tokens_from_messages`) | `x-api-key` (or `Authorization: Bearer`) |
| `GET /health` | none | none | liveness check | none |

The models each provider may serve are defined in
[`app/policies/models.py`](app/policies/models.py), which is the source of truth:

| Provider | Key variable | Models currently allowed |
| --- | --- | --- |
| OpenAI (chat) | `OPENAI_API_KEY` | `gpt-4o-mini`, `gpt-4.1-mini`, `gpt-4.1-nano`, `gpt-5-nano`, `gpt-5.4-mini`, `gpt-5.6-luna`, `gpt-6-luna` |
| OpenAI (embeddings) | `OPENAI_API_KEY` | `text-embedding-3-small` |
| Anthropic (Messages) | `ANTHROPIC_API_KEY` | `claude-haiku-5-5` |

Two OpenAI models are recommended (`gpt-5.6-luna`, `gpt-6-luna`). The other
OpenAI models still work, but each request for one logs a `model.obsolete` event.

## API documentation (Swagger UI)

The proxy documents itself with OpenAPI. When the server is running, these pages
are available:

| Page | URL | Use |
| --- | --- | --- |
| Swagger UI | `<proxy>/docs` | Browse the endpoints, read the examples, and try requests. |
| ReDoc | `<proxy>/redoc` | Read-only reference, with the same content. |
| OpenAPI schema | `<proxy>/openapi.json` | Machine-readable schema, for code generators and other tools. |

To try a protected endpoint from Swagger UI, click **Authorize** and paste your
pgl_auth token into either field. The **BearerAuth** field is for
`Authorization: Bearer`, and the **ApiKeyAuth** field is for `x-api-key`. Either one
is enough. Then open an endpoint, choose one of its examples, and click **Execute**.

The documentation is defined in [`app/api/openapi.py`](app/api/openapi.py) (tags,
descriptions, examples and the shared error responses) and in
[`app/api/schemas.py`](app/api/schemas.py) (the error and health bodies). The
routes in `app/api/` reference both. When an endpoint is added or changed, update
these files together with the tables in this README.

## How a request flows

```mermaid
flowchart LR
    student["Student client"] --> api["api/ controllers: routes, dependencies"]
    api --> auth["services/authentication: JWT and enrollment"]
    api --> quota["services/quota: per-student budget"]
    api --> policies["policies/: model and payload rules"]
    api --> services["services/: provider calls and Langfuse traces"]
    auth --> repositories["repositories/: roster lookup"]
    quota --> repositories
    services --> openai["OpenAI API"]
    services --> anthropic["Anthropic API"]
    repositories --> db["Neon Postgres"]
```

For every request, in this order:

1. The token is read from `Authorization: Bearer` or from `x-api-key`. Its
   signature and expiry are checked with `JWT_SECRET_KEY`, which must match the
   value used by `pgl_auth_server`.
2. The registration number inside the token must still be active in Neon. A token
   stays valid for its whole TTL (4 hours), so this check stops a student who was
   deactivated in the middle of that window.
3. The student's quota for the endpoint is consumed. The counter is atomic in Neon,
   so concurrent requests and several serverless instances cannot exceed the limit.
4. The body is size-limited, parsed, and stripped down to the fields the endpoint
   allows. Caps are enforced, and the model must be on the allowlist of its provider.
5. The provider is called with the real key. Langfuse records the call under the
   student's registration number, and a log event records the outcome.

## Using the proxy from a client

Students use the token from `pgl_auth` as the API key. The base URL differs by
protocol, so check which one the client expects:

| Client | `base_url` | Token header |
| --- | --- | --- |
| `ChatOpenAI`, `OpenAIEmbeddings`, OpenAI SDK | `https://<proxy>/v1` | `Authorization: Bearer` (sent by the SDK) |
| `ChatAnthropic`, Anthropic SDK | `https://<proxy>` (no `/v1`, the SDK adds it) | `x-api-key` (sent by the SDK) |

```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

openai_llm = ChatOpenAI(
    model="gpt-4o-mini",
    base_url="https://<proxy>/v1",
    api_key=token,
)

claude = ChatAnthropic(
    model="claude-haiku-5-5",
    base_url="https://<proxy>",
    api_key=token,
    max_tokens=512,
)
```

To get the token, a student registers a password and logs in through
`pgl_auth` (see that repository, or the `pgl_auth` PyPI package):

```python
from pgl_auth import PGLAuthClient

token = PGLAuthClient().login(registration_number="20231001", senha="...")
```

The proxy never receives the password.

## Guardrails

| Guardrail | Applies to | Limit | Rejected with |
| --- | --- | --- | --- |
| Chat quota per student | `/v1/chat/completions`, `/v1/messages` | 20 requests per 60 s | `429` |
| Embeddings quota per student | `/v1/embeddings` | 300 requests per 60 s | `429` |
| Body size | chat and Messages | 256 KiB | `413` |
| Body size | embeddings | 2 MiB | `413` |
| Output tokens | chat and Messages | `max_tokens` (and `max_completion_tokens`) up to 2048; Messages requires `max_tokens` | `400` |
| Completions per request | chat | `n` up to 1 | `400` |
| Embedding batch | embeddings | up to 2048 inputs per request; 300,000 characters for texts, or 300,000 tokens for token arrays | `400` |
| Embedding token array | embeddings | at most 8191 tokens per input; token ids must be non-negative integers | `400` |
| Embedding size | embeddings | `dimensions` from 1 to 1536 | `400` |
| Fields | every endpoint | only the fields listed for the endpoint are forwarded; the rest is dropped and its name is logged | none |
| `service_tier` | chat | never forwarded from the student: it changes the price and priority of a call | none (dropped) |
| `metadata` | Messages | replaced by `metadata.user_id` set by the proxy | none |

The limits live in [`app/limits.py`](app/limits.py). The field allowlists live in
[`app/policies/payloads.py`](app/policies/payloads.py).

The quota is a fixed window in Neon, stored in `pgl_proxy.rate_limits` (chat and
Messages) and `pgl_proxy.embedding_rate_limits`, implemented in
[`app/repositories/rate_limits.py`](app/repositories/rate_limits.py).

## Monitoring and logs

Langfuse traces are sent after each response, in a background task, so the flush does not
add to the response time. A provider error is flushed before the error is raised. Calls to
`/v1/messages/count_tokens` are not traced, because they generate no text.

The proxy writes one JSON object per event to stdout. Vercel keeps those lines in
the function logs, so the proxy can be followed from the Vercel dashboard without
any other tool. Langfuse holds the traces of every provider call. The logs cover
what Langfuse does not show, such as rejected requests and quota blocks.

| Event | Level | Written when | Main fields |
| --- | --- | --- | --- |
| `request.completed` | INFO (ERROR for 5xx) | every request | `method`, `path`, `status_code`, `duration_ms` |
| `request.rejected` | WARNING | a request is refused with a 4xx error | `error`, `status_code`, `method`, `path`, `detail` |
| `auth.denied` | WARNING | the registration number is unknown or inactive | `registration_number`, `reason` |
| `quota.exceeded` | WARNING | a student has used up a quota | `registration_number`, `kind`, `max_requests`, `window_seconds` |
| `model.obsolete` | WARNING | an allowed but obsolete model is requested | `model`, `recommended_models` |
| `request.fields_dropped` | INFO | the body has fields the endpoint does not forward | `endpoint`, `fields` (names only, never values) |
| `completion.succeeded` | INFO | a provider call finishes, streamed or not | `kind` (`chat`, `embeddings`, `messages`), `model`, `registration_number`, `stream`, `duration_ms`, `usage` |
| `completion.failed` | ERROR | a provider rejects or fails a call | `kind`, `model`, `registration_number`, `error`, `status_code`, `duration_ms` |

A quota block looks like this:

```json
{"timestamp": "2026-12-01T10:00:00.000+00:00", "level": "WARNING", "event": "quota.exceeded", "registration_number": "20230001", "kind": "chat", "max_requests": 20, "window_seconds": 60}
```

To follow the proxy in Vercel, open the project's runtime logs and search for the
event name, for example `"event":"quota.exceeded"`. Each line is JSON, so the
fields can be compared across requests.

`LOG_LEVEL` chooses how much is written: `INFO` (the default), `WARNING` or
`ERROR`. At `WARNING`, the rejections and blocks are kept and the routine
`request.completed` and `completion.succeeded` lines are dropped.

The logs never contain API keys, bearer tokens, the query string of a request,
prompts, or completion text. The registration number is written, because it is
the identifier the proxy already uses in Langfuse.

## Student enrollment (Neon)

Only registration numbers marked active in `pgl_proxy.students` may use the proxy,
whichever provider they call. This repository owns that table. It does not store
credentials.

1. **Create the schema and tables** (once, or whenever
   [`db/schema.sql`](db/schema.sql) changes; it is idempotent and never drops
   existing tables or rows):

   ```bash
   python -m scripts.init_db
   ```

   This creates `pgl_proxy.students`:

   | column | type | notes |
   | --- | --- | --- |
   | `registration_number` | `text` | primary key, the enrollment number |
   | `id` | `uuid` | auto-generated surrogate id |
   | `full_name` | `text` | from Canvas "Nome" |
   | `login_id` | `text` | from Canvas "ID de Login" |
   | `sis_id` | `text` | from Canvas "ID do SIS" |
   | `course` | `text` | from Canvas "Seção" |
   | `role` | `text` | from Canvas "Papel" |
   | `is_active` | `boolean` | defaults to `true` |
   | `last_modified` | `timestamptz` | updated by a trigger on `UPDATE` |

   and the two quota tables, `pgl_proxy.rate_limits` and
   `pgl_proxy.embedding_rate_limits`, with the columns `registration_number`,
   `window_start` and `request_count`.

2. **Manage registration numbers** with the companion CLI:

   ```bash
   python -m scripts.manage_students add 20231001 20231002
   python -m scripts.manage_students deactivate 20231001
   python -m scripts.manage_students activate 20231001
   python -m scripts.manage_students list
   ```

   For a full roster exported from Canvas ("People" page, exported as CSV, or
   transcribed into [`db/roster.csv`](db/roster.csv) with the columns
   `registration_number,full_name,login_id,sis_id,course,role`), import it in bulk.
   The import upserts by registration number and marks every row active:

   ```bash
   python -m scripts.import_students_csv db/roster.csv
   ```

## Configuration

Set these variables locally (or in a `.env` file, which `.gitignore` excludes) and
in the Vercel project settings:

| Variable | Required | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | yes | Key for the OpenAI endpoints. |
| `ANTHROPIC_API_KEY` | yes | Key for the Anthropic endpoint. |
| `NEON_DATABASE_URL` | yes | Neon connection string for the roster and the quotas. |
| `JWT_SECRET_KEY` | yes | Must be the same value configured on `pgl_auth_server`. |
| `LANGFUSE_PUBLIC_KEY` | yes | Langfuse project key used for traces. |
| `LANGFUSE_SECRET_KEY` | yes | Langfuse project secret. |
| `LANGFUSE_BASE_URL` | no | Langfuse host. Defaults to Langfuse Cloud. Replaces the deprecated `LANGFUSE_HOST`. |
| `LOG_LEVEL` | no | `INFO` (default), `WARNING` or `ERROR`. See [Monitoring and logs](#monitoring-and-logs). |

`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `NEON_DATABASE_URL` and `JWT_SECRET_KEY` are
read when the app is imported, so the proxy does not start while any of them is
missing. The Langfuse keys are needed for traces only.

## Running locally

```bash
pip install -r requirements.txt

export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export LANGFUSE_PUBLIC_KEY="pk-lf-..."
export LANGFUSE_SECRET_KEY="sk-lf-..."
export LANGFUSE_BASE_URL="https://cloud.langfuse.com"  # or your self-hosted URL
export NEON_DATABASE_URL="postgresql://..."
export JWT_SECRET_KEY="..."  # must match pgl_auth_server's JWT_SECRET_KEY

python -m scripts.init_db  # once, to create the schema and tables
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

## Adding a provider or an endpoint

The layers are the same for every provider. Adding one means touching these
places, in this order:

1. **Configuration.** Read the new key in [`app/config.py`](app/config.py) from
   the environment, and document it in the table above.
2. **Provider client.** Create one SDK client in `app/services/<provider>_client.py`.
   Create it once, at import, like the existing OpenAI and Anthropic clients.
3. **Policies.** Add the allowlist of models to
   [`app/policies/models.py`](app/policies/models.py), and the field allowlist
   and caps to [`app/policies/payloads.py`](app/policies/payloads.py). Policies are
   pure: they raise domain errors from [`app/errors.py`](app/errors.py) and do not
   know about HTTP.
4. **Service.** Add the calls to `app/services/`. Trace each call in Langfuse
   under the student's `user_id`, and write `completion.succeeded` or
   `completion.failed` with the provider's `kind`. Catch only the provider SDK's
   own error type, so that unexpected errors still surface.
5. **Controller.** Add the route in `app/api/`. The route depends on an existing
   quota dependency (`require_chat_quota` or `require_embeddings_quota`), or on a
   new one in `app/api/dependencies.py` if the endpoint has its own quota.
6. **Registration.** Include the router in [`app/main.py`](app/main.py).
7. **Tests.** Mirror the layers under `tests/`. Add endpoint tests with a mock
   fixture in `tests/conftest.py` (the existing ones mock the provider call, so no
   real key or network is needed), plus unit tests for the policy and the service.
   Langfuse tracing is off in the test environment (`LANGFUSE_TRACING_ENABLED=false`).
8. **Documentation.** Update this README: the endpoints table, the providers table,
   the configuration table, and the event table if a new event was added.

## Project structure

```
app/
  main.py                  Assembly only: lifespan, FastAPI app, error handlers, routers
  errors.py                Domain errors (no HTTP): invalid request, auth, access, quota, size
  observability.py         Structured JSON logs to stdout, and the request log middleware
  limits.py                Numeric caps on tokens, completions, body sizes and quotas
  db.py                    Shared Neon connection pool (created and closed here)
  config.py                Environment-derived configuration
  api/                     Controllers: HTTP only
    dependencies.py        Authentication and quota dependencies used by the routes
    error_handlers.py      Maps each domain error to its HTTP status code (only place)
    request_body.py        Size-limited JSON body reader
    chat.py                POST /v1/chat/completions
    embeddings.py          POST /v1/embeddings
    messages.py            POST /v1/messages
    health.py              GET /health
    openapi.py             Swagger UI content: tags, descriptions, examples, shared errors
    schemas.py             Error and health response models shown in the schema
  services/                Business logic: no HTTP, no SQL
    authentication.py      Token verification and the active-enrollment check
    quota.py               Per-student budgets for chat and embeddings
    completions.py         OpenAI calls (plain, streamed and embeddings), traced in Langfuse
    messages.py            Anthropic Messages calls (plain and streamed), traced as Langfuse generations
    openai_client.py       Single Langfuse-instrumented OpenAI client
    anthropic_client.py    Single Anthropic SDK client
  policies/                Pure rules: no I/O
    models.py              Model allowlists per provider and the obsolete-model warning
    payloads.py            Field allowlists and cost checks per endpoint
  repositories/           Data access: SQL only, no business rules
    students.py            Roster lookup in pgl_proxy.students
    rate_limits.py         Fixed-window counters for the quotas
db/
  schema.sql               DDL for the roster and the quota tables
scripts/
  init_db.py               Creates the schema and tables in Neon (run once)
  import_students_csv.py   Imports the roster CSV into pgl_proxy.students
  manage_students.py       CLI to add, activate, deactivate and list registration numbers
tests/
  conftest.py              Shared fixtures: test client, provider and repository mocks
  test_health.py           GET /health
  test_validate_model.py   Model allowlists and the obsolete-model event
  test_chat_completions.py Endpoint tests for POST /v1/chat/completions
  test_embeddings.py       Endpoint tests for POST /v1/embeddings
  test_messages.py         Endpoint tests for POST /v1/messages
  test_count_tokens.py     Endpoint tests for POST /v1/messages/count_tokens
  test_langchain_compatibility.py  Token arrays, thinking, stream_options, dropped fields
  test_observability.py    Log events, LOG_LEVEL and the request log
  test_openapi.py          Swagger UI, schema, security schemes, examples and error responses
  api/                     Each domain error maps to its status code
  services/                Authentication, completions, quotas and Messages helpers
  policies/                Field allowlists, caps and the Messages payload rules
  repositories/            Roster lookup and fixed-window counters, with fake pools
.github/workflows/
  ci.yml                   Pipeline: structure, lint, tests with coverage, security
.pylintrc                  Lint configuration (app and scripts strict, tests relaxed)
vercel.json                Vercel deployment configuration
requirements.txt           Runtime dependencies, pinned
requirements-dev.txt       Runtime and quality dependencies, pinned
```

## Testing

Install the dev dependencies and run the suite:

```bash
pip install -r requirements-dev.txt
pytest -v
```

Quality checks run in CI. They can be run locally with the same commands:

```bash
pylint app scripts                                   # strict: must score 10/10
pylint tests --disable=missing-function-docstring,missing-module-docstring,redefined-outer-name,import-outside-toplevel,wrong-import-position,line-too-long
pytest --cov=app --cov-fail-under=80                 # coverage gate
bandit -r app scripts -ll -s B608                    # security lint
pip-audit -r requirements.txt                        # known vulnerabilities
```

The suite mocks every provider client and the Neon lookups (see
[`tests/conftest.py`](tests/conftest.py)), so it needs no real API key, database or
network access. Test JWTs are signed locally with a fixed test secret, the same way
`pgl_auth_server` signs real ones. The tests cover:

- Authentication: the `Authorization` and `x-api-key` headers, malformed, invalid,
  expired and wrong-secret tokens, inactive and unknown registration numbers.
- Quotas: limits, messages and the `429` when a budget is used up.
- Policies: model allowlists per provider, field allowlists and caps.
- Endpoints, end to end: missing auth, disallowed models, quotas, body limits,
  successful calls, streaming in each provider's format, and upstream errors.
- Repositories, with fake pools: roster lookup and fixed-window counters.
- Errors: each domain error maps to the right status code.
- Logs: event names and fields, `LOG_LEVEL`, one handler, no query string, and no
  token, query value or prompt text in the output.

## Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push and pull
request. Each job must pass for the pipeline to succeed:

| Job | What it checks |
| --- | --- |
| Project structure | Required files exist, `.env` is ignored and never tracked, Vercel builds `app/main.py`, and every dependency is pinned. |
| Lint (pylint) | `app` and `scripts` score 10/10. `tests` is checked with the test idioms relaxed. |
| Unit tests and coverage | The suite runs on Python 3.11, 3.12 and 3.13, with a coverage gate of 80% on `app`. |
| Security | bandit, pip-audit over the pinned requirements, and gitleaks over the full git history. |

`B608` is skipped in bandit on purpose: the table name in
`app/repositories/rate_limits.py` comes from the fixed `RATE_LIMIT_TABLES` mapping,
and every value is a bound query parameter.

`not-context-manager` is disabled in `.pylintrc` because pylint cannot see that
Langfuse's `propagate_attributes` is a context manager.

## Deployment (Vercel)

[`vercel.json`](vercel.json) deploys `app/main.py` as a Python serverless function
with `@vercel/python`, routing every path to the FastAPI app.

Set the variables from the [Configuration](#configuration) table in the Vercel
project settings before deploying. `JWT_SECRET_KEY` must be the exact value
configured on `pgl_auth_server`, since that service signs the tokens the proxy
verifies.

> **Streaming caveat:** Vercel serverless functions have an execution time limit
> (10 s on the free plan, longer on paid plans). A streamed response from any
> provider that runs longer than that is cut off. If long generations are common,
> host the proxy on a platform with long-lived processes (for example Render,
> Fly.io or Railway).

## Status and known limits

- The OpenAI endpoints are in use. The Anthropic endpoint (`/v1/messages`, model
  `claude-haiku-5-5`) is implemented and covered by tests with a mocked SDK client.
  It still needs a live check with a real key and an enrolled student.
- Errors returned by a provider are not mapped to their own status codes yet. The
  proxy answers `500`, and the provider's status is only in the `completion.failed`
  log event. Mapping them is a planned follow-up.
- The Anthropic endpoint uses the native protocol. Anthropic's OpenAI-compatible
  layer is not used, because Anthropic documents it as a testing tool and it ignores
  `metadata`.
- LangChain compatibility, as checked against `langchain-openai` 1.8.5 and
  `langchain-anthropic` 1.7.13:
  - `OpenAIEmbeddings` works with its default settings. It sends token arrays,
    which the proxy accepts.
  - `ChatAnthropic` extended thinking (`thinking`) is forwarded.
  - `temperature`, `top_p` and `top_k` are not forwarded to Anthropic. The
    `claude-haiku-5-5` model rejects them with a 400 ("deprecated for this model").
    `ChatAnthropic` sends `temperature` by default, so the proxy drops it and
    logs the field name. Students who pass these values get the model's defaults.
  - `ChatOpenAI` `stream_options` (used for token usage in streams),
    `reasoning_effort` and `parallel_tool_calls` are forwarded.
  - `get_num_tokens_from_messages` works through `/v1/messages/count_tokens`.
  - Fields the proxy does not forward are dropped, and only their names are
    logged, as `request.fields_dropped`.
  - These checks read the library code. A live run with a real key and an
    enrolled student is still pending.

## Architecture overview

```mermaid
flowchart LR
    repo["pgl_proxy"]
    repo --> d0["app/: controllers, services, policies, repositories"]
    repo --> d1["db/: schema"]
    repo --> d2["scripts/: roster and schema tools"]
    repo --> d3["tests/: unit and endpoint tests"]
```

### Layers

The code follows a controller, service and repository split. Each layer may only
call the layers below it:

| Layer | Folder | Responsibility | Knows about |
| --- | --- | --- | --- |
| Controller | `app/api/` | Routes, dependencies and error-to-HTTP mapping | HTTP, services, policies |
| Service | `app/services/` | Authentication, quotas and provider calls | Policies, repositories, domain errors |
| Policy | `app/policies/` | Allowlists and payload checks, as pure functions | Domain errors only |
| Repository | `app/repositories/` | SQL queries on the Neon tables | `app/db.py` (the pool) |

The logs in `app/observability.py` are the one cross-cutting concern: every layer
may write an event, and none of them depends on the logs to work.

Services and policies raise domain errors from `app/errors.py` and never an HTTP
exception. The only mapping from errors to status codes is
`app/api/error_handlers.py`, so a status code can be changed in one place.
