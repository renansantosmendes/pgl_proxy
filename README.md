# PGL OpenAI Proxy

![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-in_use-009688?logo=fastapi&logoColor=white) ![uvicorn](https://img.shields.io/badge/uvicorn-in_use-499848) ![OpenAI](https://img.shields.io/badge/OpenAI-in_use-412991?logo=openai&logoColor=white) ![Langfuse](https://img.shields.io/badge/Langfuse-in_use-000000) ![pytest](https://img.shields.io/badge/pytest-in_use-0A9EDC?logo=pytest&logoColor=white) ![Vercel](https://img.shields.io/badge/Vercel-deploy-000000?logo=vercel&logoColor=white) ![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI-2088FF?logo=githubactions&logoColor=white)

A lightweight FastAPI reverse proxy that sits between students' LangChain
clients and the OpenAI and Anthropic APIs, so the real provider keys are never
exposed to students. Every request is traced in [Langfuse](https://langfuse.com) for
monitoring (cost, latency, prompts, completions, errors).

The proxy serves two protocols:

- `POST /v1/chat/completions` and `POST /v1/embeddings`: the OpenAI protocol,
  for `ChatOpenAI` and `OpenAIEmbeddings`.
- `POST /v1/messages`: the native Anthropic Messages protocol, for
  `ChatAnthropic`, with the Claude Haiku 5.5 model (`claude-haiku-5-5`).

## How it works

1. Students obtain a short-lived JWT from
   [`pgl_auth_server`](https://pgl-auth-server.vercel.app) — typically via
   the `pgl_auth` PyPI package (`PGLAuthClient().login(registration_number, senha)`),
   which itself verifies registration_number/senha (bcrypt, `pgl_auth.students`) and
   confirms the registration number is enrolled/active in `pgl_proxy.students`. This
   proxy is never told the student's password.
2. Students configure LangChain's `ChatOpenAI` (or the raw OpenAI SDK) to
   point at this proxy (`base_url="http://your-server:8000/v1"`), setting
   that JWT as the `api_key`. The SDK sends it as an
   `Authorization: Bearer <token>` header. `ChatAnthropic` sends the same
   token in the `x-api-key` header, and the proxy accepts either one.
3. This server verifies the token's signature and expiry (`JWT_SECRET_KEY`,
   shared with `pgl_auth_server`), re-checks the registration number is still active
   in Neon (defense in depth against a mid-window deactivation, since the
   token itself stays valid for its whole 4h TTL), validates the requested
   model against an allowlist, then uses the **real** OpenAI API key (read
   from an environment variable) to call OpenAI via the
   Langfuse-instrumented OpenAI SDK client.
4. The real OpenAI and Anthropic keys live only on the server and are never
   sent to, or seen by, student code.
5. Every call is automatically traced in Langfuse: prompts, completions,
   token usage, latency, and errors — each trace tagged with the student's
   registration number as `user_id` (via `langfuse.propagate_attributes`), so you can
   filter/group usage per student in the Langfuse dashboard.

This repo owns *enrollment* (who's taking the course and currently active)
but not *credentials* — passwords and token issuance live in the separate
`pgl_auth` (client library) / `pgl_auth_server` (token-issuing API) repos.

## Project structure

```
app/
  main.py                  Assembly only: lifespan, FastAPI app, error handlers, routers
  errors.py                Domain errors (no HTTP): invalid request, auth, access, quota, size
  observability.py         Structured JSON logs to stdout, and the request log middleware
  limits.py                Numeric caps on tokens, completions, body sizes and rate limits
  db.py                    Shared Neon connection pool (created and closed here)
  config.py                Environment-derived configuration
  api/                     Controllers: HTTP only
    dependencies.py        Authentication and quota dependencies used by the routes
    error_handlers.py      Maps each domain error to its HTTP status code (only place)
    request_body.py        Size-limited JSON body reader
    chat.py                POST /v1/chat/completions
    embeddings.py          POST /v1/embeddings
    messages.py            POST /v1/messages (Anthropic Messages protocol)
    health.py              GET /health
  services/                Business logic: no HTTP, no SQL
    authentication.py      Bearer JWT verification and active-enrollment check
    quota.py               Per-student chat and embeddings budgets
    completions.py         OpenAI calls (plain, streamed and embeddings), traced in Langfuse
    messages.py            Anthropic Messages calls (plain and streamed), traced as Langfuse generations
    openai_client.py       Single Langfuse-instrumented OpenAI client
    anthropic_client.py    Single Anthropic SDK client
  policies/                Pure rules: no I/O
    models.py              Model allowlists (OpenAI, embeddings and Claude) and the obsolete-model warning
    payloads.py            Field allowlists and cost checks for chat, embeddings and Messages bodies
  repositories/            Data access: SQL only, no business rules
    students.py            Roster lookup in pgl_proxy.students
    rate_limits.py         Fixed-window counters in pgl_proxy.rate_limits and embedding_rate_limits
db/
  schema.sql            DDL for the pgl_proxy.students table
scripts/
  init_db.py             Creates the schema/table in Neon (run once)
  import_students_csv.py Imports the roster CSV into pgl_proxy.students
  manage_students.py      CLI to add/activate/deactivate/list registration numbers
tests/
  conftest.py            Shared fixtures (test client, mocked OpenAI and repository calls)
  test_health.py         Tests for GET /health
  test_validate_model.py Tests for the model allowlist and the obsolete-model warning
  test_chat_completions.py  Endpoint tests for POST /v1/chat/completions
  test_embeddings.py     Endpoint tests for POST /v1/embeddings
  test_messages.py       Endpoint tests for POST /v1/messages (x-api-key, streaming, quota)
  test_observability.py  Structured log events, LOG_LEVEL and the request log
  api/
    test_error_handlers.py Each domain error maps to its status code
  services/
    test_authentication.py Token extraction, decoding and roster check
    test_completions.py    Success and failure events of OpenAI calls, with no prompt text
    test_message_helpers.py Usage mapping and stream event collection for Messages
    test_quota.py          Quota limits, messages and enforcement
  policies/
    test_payloads.py       Field allowlists and cost checks
    test_messages_payload.py Messages field allowlist, max_tokens and messages checks
  repositories/
    test_students.py       Roster lookup with a fake pool
    test_rate_limits.py    Fixed-window logic with a fake connection
.github/workflows/
  ci.yml              GitHub Actions pipeline: structure, lint, tests with coverage, security
.pylintrc             Lint configuration (app and scripts strict, tests with relaxed idioms)
vercel.json           Vercel deployment configuration
requirements.txt      Runtime dependencies, pinned
requirements-dev.txt  Runtime + test and quality dependencies, pinned
```

## API

### `POST /v1/chat/completions`

Mirrors OpenAI's `POST /v1/chat/completions` so LangChain's `ChatOpenAI` (or
the raw OpenAI SDK) can talk to it without any code changes beyond setting
`base_url` and `api_key` (the student's JWT from `pgl_auth_server`). Accepts
the same JSON body as OpenAI (`model`, `messages`, `stream`, etc.).

- Returns `401` if no token was sent, it's malformed, invalid, or expired.
- Returns `403` if the registration number is inactive, or if the requested model is
  not in the allowlist.
- Returns `429` if the registration number has exceeded its request rate limit.
- Returns `413` if the request body is too large.
- Returns `400` if the `model` field is missing, the body isn't valid JSON,
  or `max_tokens`/`n` exceed their caps.
- Returns the chat completion JSON for regular requests, or relays a
  server-sent events stream when `"stream": true` is set.

### `POST /v1/messages`

Mirrors Anthropic's `POST /v1/messages`, so LangChain's `ChatAnthropic` can
talk to the proxy by changing only `base_url` and `api_key`. The student's JWT
is sent in the `x-api-key` header, which is where the Anthropic SDK puts the key.

```python
from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(
    model="claude-haiku-5-5",
    base_url="https://pgl-proxy.vercel.app",  # or your self-hosted URL, without /v1
    api_key=token,                           # the student's pgl_auth JWT
    max_tokens=512,
)
llm.invoke("Explique o que é um proxy reverso.")
```

- The body follows Anthropic's Messages schema, and `max_tokens` is required.
  It must be between 1 and 2048.
- Only the Claude model in the allowlist is accepted (see below). Any other
  model returns `403`.
- The proxy sets `metadata.user_id` to the student's registration number and
  ignores any `metadata` the student sends.
- Returns `401`, `403`, `429` and `413` in the same cases as the other endpoints.
  `400` is returned when `max_tokens` or `messages` is missing or invalid.
- Returns the Messages JSON for regular requests. With `"stream": true` (sent
  when you call `llm.stream()` in `ChatAnthropic`), it relays Anthropic's
  server-sent events unchanged, with an `event:` line and a `data:` line for each event.
- The request uses the same per-student chat quota as `/v1/chat/completions`.

### `GET /health`

Simple liveness check. Returns `{"status": "ok"}`.

## Allowed models

The set of models students may request is defined in `ALLOWED_MODELS` in
[`app/policies/models.py`](app/policies/models.py). Requests for any other model are rejected
before they reach OpenAI, keeping costs predictable.

Claude models are allowed on `/v1/messages` only, through `ALLOWED_ANTHROPIC_MODELS`.
The enabled model is `claude-haiku-5-5`. Embeddings have their own allowlist,
`ALLOWED_EMBEDDING_MODELS`.

Two OpenAI models are recommended: `gpt-5.6-luna` and `gpt-6-luna` (`RECOMMENDED_MODELS`). The other
allowed models still work, but each request for one logs a warning that the model is obsolete.
The proxy does not block them, so students are not interrupted.

## Abuse protection

Beyond the model allowlist, the proxy applies a few more guardrails before
forwarding a request to OpenAI. The field allowlists and cost checks live in
[`app/policies/payloads.py`](app/policies/payloads.py), and the numeric caps
live in [`app/limits.py`](app/limits.py):

- **Payload allowlist** (`ALLOWED_PAYLOAD_FIELDS`): only known OpenAI chat
  completion fields are forwarded — anything else in the request body is
  dropped, so a student can't smuggle in unexpected fields (including a
  `metadata` field, which would otherwise collide with the one the proxy
  adds itself for Langfuse).
- **Cost caps**: `max_tokens`/`max_completion_tokens` above
  `MAX_TOKENS_LIMIT` (2048) or `n` above `MAX_N` (1) are rejected with
  `400`, capping the worst case cost of a single request.
- **Request body size limit**: bodies over `MAX_REQUEST_BODY_BYTES`
  (256 KiB) are rejected with `413` before being parsed.
- **Per-registration-number rate limit**: `RATE_LIMIT_MAX_REQUESTS` (20) requests per
  `RATE_LIMIT_WINDOW_SECONDS` (60) window, enforced atomically in Neon
  (`pgl_proxy.rate_limits`, see [`app/repositories/rate_limits.py`](app/repositories/rate_limits.py)) — this works
  correctly even across multiple serverless instances, unlike an in-memory
  counter would.

## Monitoring and logs

The proxy writes one JSON object per event to stdout. Vercel keeps those
lines in the function logs, so you can follow the proxy from the Vercel
dashboard without any other tool. Langfuse still holds the traces of the
OpenAI calls; these logs cover what Langfuse does not show, such as rejected
requests and quota blocks.

| Event | Level | Written when | Main fields |
| --- | --- | --- | --- |
| `request.completed` | INFO (ERROR for 5xx) | every request | `method`, `path`, `status_code`, `duration_ms` |
| `request.rejected` | WARNING | a request is refused with a 4xx error | `error`, `status_code`, `method`, `path`, `detail` |
| `auth.denied` | WARNING | the registration number is unknown or inactive | `registration_number`, `reason` |
| `quota.exceeded` | WARNING | a student has used up the chat or embeddings budget | `registration_number`, `kind`, `max_requests`, `window_seconds` |
| `model.obsolete` | WARNING | an allowed but obsolete model is requested | `model`, `recommended_models` |
| `completion.succeeded` | INFO | a provider call finishes, streamed or not | `kind` (`chat`, `embeddings` or `messages`), `model`, `registration_number`, `stream`, `duration_ms`, `usage` |
| `completion.failed` | ERROR | a provider rejects or fails a call | `kind`, `model`, `registration_number`, `error`, `status_code`, `duration_ms` |

A quota block looks like this in the log:

```json
{"timestamp": "2026-12-01T10:00:00.000+00:00", "level": "WARNING", "event": "quota.exceeded", "registration_number": "20230001", "kind": "chat", "max_requests": 20, "window_seconds": 60}
```

To follow the proxy in Vercel, open the project, go to its logs (runtime
logs), and search for the event name, for example `"event":"quota.exceeded"`
or `"event":"completion.failed"`. Each line can be read as JSON, so the
fields can be compared across requests.

Set `LOG_LEVEL` in the Vercel project to `INFO` (the default), `WARNING` or
`ERROR` to choose how much is written. The events are written at the level
listed in the table, so `WARNING` keeps the rejections and blocks and drops
the routine `request.completed` and `completion.succeeded` lines.

What the logs never contain: API keys, bearer tokens, the query string of a
request, prompts, or completion text. The registration number is written,
because it is the identifier the proxy already uses for Langfuse.

## Student enrollment (Neon)

Only registration numbers registered and marked active in `pgl_proxy.students` may
authenticate (whether getting a token from `pgl_auth_server`, or using this
proxy with one). This repo owns that table; it does not store credentials.

1. **Create the schema/tables** (once, or whenever
   [`db/schema.sql`](db/schema.sql) changes — it's idempotent and never
   drops existing tables or rows):

   ```bash
   python -m scripts.init_db
   ```

   This creates `pgl_proxy.students`:

   | column          | type          | notes                                  |
   |-----------------|---------------|------------------------------------------|
   | `registration_number` | `text`  | primary key, the enrollment number     |
   | `id`            | `uuid`        | auto-generated surrogate id            |
   | `full_name`     | `text`        | from Canvas "Nome"                     |
   | `login_id`      | `text`        | from Canvas "ID de Login"               |
   | `sis_id`        | `text`        | from Canvas "ID do SIS"                 |
   | `course`        | `text`        | from Canvas "Seção"                     |
   | `role`          | `text`        | from Canvas "Papel"                     |
   | `is_active`     | `boolean`     | defaults to `true`                     |
   | `last_modified` | `timestamptz` | auto-updated by a trigger on `UPDATE`  |

   ...and `pgl_proxy.rate_limits`, used by the abuse-protection rate
   limiter (see above):

   | column          | type          | notes                                  |
   |-----------------|---------------|------------------------------------------|
   | `registration_number` | `text`  | primary key, references `students`     |
   | `window_start`  | `timestamptz` | start of the current fixed window      |
   | `request_count` | `int`         | requests counted in the current window |

2. **Manage registration numbers** with the companion CLI:

   ```bash
   python -m scripts.manage_students add 20231001 20231002
   python -m scripts.manage_students deactivate 20231001
   python -m scripts.manage_students activate 20231001
   python -m scripts.manage_students list
   ```

   For a full roster export from Canvas ("People" page → export as CSV,
   or transcribed into [`db/roster.csv`](db/roster.csv) with columns
   `registration_number,full_name,login_id,sis_id,course,role`), bulk-import it
   instead — this upserts by registration_number and marks every imported row active:

   ```bash
   python -m scripts.import_students_csv db/roster.csv
   ```

3. Once enrolled, students register a password and log in through
   `pgl_auth_server` (see that repo, or the `pgl_auth` PyPI package), and
   set the resulting JWT as `api_key`, e.g.:

   ```python
   from pgl_auth import PGLAuthClient
   token = PGLAuthClient().login(registration_number="20231001", senha="...")

   ChatOpenAI(base_url="http://your-server:8000/v1", api_key=token)
   ```

## Running locally

```bash
pip install -r requirements.txt

export OPENAI_API_KEY="sk-..."
export ANTHROPIC_API_KEY="sk-ant-..."
export LANGFUSE_PUBLIC_KEY="pk-lf-..."
export LANGFUSE_SECRET_KEY="sk-lf-..."
export LANGFUSE_HOST="https://cloud.langfuse.com"  # or your self-hosted URL
export NEON_DATABASE_URL="postgresql://..."
export JWT_SECRET_KEY="..."  # must match pgl_auth_server's JWT_SECRET_KEY

python -m scripts.init_db  # once, to create the schema/table
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Alternatively, put these values in a local `.env` file (already excluded
from version control by `.gitignore`) and load it with your tool of choice
before starting the server.

## Testing

Install the dev dependencies and run the suite with `pytest`:

```bash
pip install -r requirements-dev.txt
pytest -v
```

Quality checks run in CI, and you can run them locally with the same commands:

```bash
pylint app scripts                                   # strict: must score 10/10
pylint tests --disable=missing-function-docstring,missing-module-docstring,redefined-outer-name,import-outside-toplevel,wrong-import-position,line-too-long
pytest --cov=app --cov-fail-under=80                 # coverage gate
bandit -r app scripts -ll -s B608                    # security lint
pip-audit -r requirements.txt                        # known vulnerabilities
```

The test suite mocks both the OpenAI client and the Neon lookup entirely
(see [`tests/conftest.py`](tests/conftest.py)), so no real API key,
database, or network access is required to run it. Test JWTs are minted
locally with a fixed test `JWT_SECRET_KEY`, matching how `pgl_auth_server`
signs real ones. It covers:

- The `/health` endpoint.
- The authentication service (`authenticate_bearer_token`): missing or
  malformed header, invalid, wrong-secret or expired token, inactive or
  unknown registration number, valid token.
- The quota service (`enforce_quota`): limits, messages, and the 429 when
  the budget is used up.
- The model allowlist (`validate_model`) and the payload checks
  (`sanitize_payload`, `sanitize_embedding_payload`, `sanitize_messages_payload`).
- The Messages endpoint (`/v1/messages`): the `x-api-key` header, streaming
  events in Anthropic's format, the `user_id` sent to Anthropic, and the
  quota and error cases.
- The repositories, with a fake pool: roster lookup and the fixed-window
  counter (new window, increment, limit reached, unknown kind).
- The error handler: every domain error becomes the right HTTP status.
- The structured logs: event names and fields, `LOG_LEVEL`, one handler
  installed once, and the request log without the query string. The tests
  also check that tokens, query values and prompt text never reach the logs.
- `/v1/chat/completions` and `/v1/embeddings` end to end: missing auth,
  missing or disallowed models, quotas, body limits, successful completions,
  streaming (SSE), and upstream error propagation.

## Continuous integration

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push and pull request. Each job
must pass for the pipeline to succeed:

| Job | What it checks |
| --- | --- |
| Project structure | Required files exist, `.env` is ignored and never tracked, Vercel builds `app/main.py`, and every dependency is pinned. |
| Lint (pylint) | `app` and `scripts` score 10/10. `tests` is checked with the test idioms relaxed. |
| Unit tests and coverage | The suite runs on Python 3.11, 3.12 and 3.13, with a coverage gate of 80% on `app`. |
| Security | bandit, pip-audit over the pinned requirements, and gitleaks over the full git history. |

`B608` is skipped in bandit on purpose: the table name in
`app/repositories/rate_limits.py` comes from the fixed `RATE_LIMIT_TABLES` mapping,
and every value is a bound query parameter.

`not-context-manager` is disabled in `.pylintrc` because pylint cannot see that Langfuse's
`propagate_attributes` is a context manager.

## Deployment (Vercel)

[`vercel.json`](vercel.json) deploys `app/main.py` as a Python serverless
function using `@vercel/python`, routing every path to the FastAPI app.

Set the following environment variables in the Vercel project settings
before deploying:

- `OPENAI_API_KEY`
- `ANTHROPIC_API_KEY` — the Anthropic key used for the Claude models. The
  proxy does not start without it, like the OpenAI key.
- `LANGFUSE_PUBLIC_KEY`
- `LANGFUSE_SECRET_KEY`
- `LANGFUSE_HOST`
- `NEON_DATABASE_URL`
- `JWT_SECRET_KEY` — must be the exact same value configured on
  `pgl_auth_server`, since that's the service that actually signs the
  tokens this proxy verifies.
- `LOG_LEVEL` (optional) — `INFO` by default. See
  [Monitoring and logs](#monitoring-and-logs).

> **Streaming caveat:** Vercel serverless functions have an execution time
> limit (10s on the free plan, longer on paid plans). If streamed OpenAI
> responses run longer than that limit, consider hosting the proxy on a
> platform with long-lived processes instead (e.g. Render, Fly.io,
> Railway).

## Architecture overview

```mermaid
flowchart LR
    repo["pgl_proxy"]
    repo --> d0["app/"]
    repo --> d1["db/"]
    repo --> d2["examples/"]
    repo --> d3["scripts/"]
    repo --> d4["tests/"]
```

### Layers

The code follows a controller, service and repository split. Each layer may
only call the layers below it:

| Layer | Folder | Responsibility | Knows about |
| --- | --- | --- | --- |
| Controller | `app/api/` | Routes, dependencies and error-to-HTTP mapping | HTTP, services, policies |
| Service | `app/services/` | Authentication, quotas and OpenAI calls | Policies, repositories, domain errors |
| Policy | `app/policies/` | Allowlists and payload checks, as pure functions | Domain errors only |
| Repository | `app/repositories/` | SQL queries on the Neon tables | `app/db.py` (the pool) |

The logs in `app/observability.py` are the one cross-cutting concern: every
layer may write an event, and none of them depends on the logs to work.

Services and policies raise domain errors from `app/errors.py`, and never an
HTTP exception. The only mapping from errors to status codes is
`app/api/error_handlers.py`, so a status code can be changed in one place.

Each request goes through the layers in this order:

```mermaid
flowchart LR
    student["Student client"] --> api["api/ controllers"]
    api --> policies["policies/ allowlists and payload checks"]
    api --> services["services/ authentication, quota, completions"]
    services --> repositories["repositories/ students, rate_limits"]
    repositories --> db["db.py Neon pool"]
    services --> openai["OpenAI API through the Langfuse client"]
```
