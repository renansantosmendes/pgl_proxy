import json
import logging
import os
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock

import jwt
import pytest
from fastapi.testclient import TestClient

# Environment variables must exist before `app.main` is imported, since the
# module reads OPENAI_API_KEY at import time (os.environ["OPENAI_API_KEY"]).
os.environ.setdefault("OPENAI_API_KEY", "sk-test-dummy-key")
os.environ.setdefault("ANTHROPIC_API_KEY", "sk-ant-test-dummy-key")
os.environ.setdefault("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
os.environ.setdefault("LANGFUSE_SECRET_KEY", "sk-lf-test")
os.environ.setdefault("LANGFUSE_HOST", "https://cloud.langfuse.com")
os.environ.setdefault("LANGFUSE_TRACING_ENABLED", "false")
os.environ.setdefault(
    "NEON_DATABASE_URL", "postgresql://user:pass@localhost/dummy"
)
os.environ.setdefault("JWT_SECRET_KEY", "test-jwt-secret-at-least-32-bytes-long")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import main as app_main  # noqa: E402
from app.repositories import rate_limits as rate_limits_repository  # noqa: E402
from app.repositories import students as students_repository  # noqa: E402
from app.services.anthropic_client import anthropic_client  # noqa: E402
from app.services.openai_client import openai_client  # noqa: E402

ANTHROPIC_MESSAGE_PAYLOAD = {
    "id": "msg_test",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "Ola"}],
    "stop_reason": "end_turn",
    "usage": {"input_tokens": 12, "output_tokens": 3},
}

#: A registration number used by tests that need a valid, active student
#: without touching the real Neon database.
ACTIVE_REGISTRATION_NUMBER = "20230001"


def make_messages_body(**overrides) -> dict:
    """Build a valid Messages API request body, with optional field overrides.

    Parameters
    ----------
    **overrides : object
        Fields to set or replace in the default body.

    Returns
    -------
    dict
        A Messages request body for the Haiku 5.5 model.
    """
    body = {
        "model": "claude-haiku-5-5",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "oi"}],
    }
    body.update(overrides)
    return body


def make_token(registration_number: str = ACTIVE_REGISTRATION_NUMBER, expires_in: int = 3600) -> str:
    """Sign a test JWT the same way pgl_auth_server would, using the test secret."""
    now = int(time.time())
    return jwt.encode(
        {"sub": registration_number, "iat": now, "exp": now + expires_in},
        os.environ["JWT_SECRET_KEY"],
        algorithm="HS256",
    )


@pytest.fixture
def client():
    return TestClient(app_main.app)


@pytest.fixture
def mock_is_enrollment_active(monkeypatch):
    """Replace the Neon lookup with an AsyncMock.

    Defaults to treating `ACTIVE_REGISTRATION_NUMBER` as active and
    everything else as inactive/unknown, mirroring what a real lookup
    would do. Tests can override `mock.side_effect` for other scenarios.
    """
    mock = AsyncMock(
        side_effect=lambda registration_number: registration_number
        == ACTIVE_REGISTRATION_NUMBER
    )
    monkeypatch.setattr(students_repository, "is_enrollment_active", mock)
    return mock


@pytest.fixture
def mock_check_rate_limit(monkeypatch):
    """Replace the Neon rate limiter with an AsyncMock that always allows.

    Tests that need to simulate an exhausted quota can set
    `mock.return_value = False` (or a `side_effect`).
    """
    mock = AsyncMock(return_value=True)
    monkeypatch.setattr(rate_limits_repository, "check_and_increment_rate_limit", mock)
    return mock


@pytest.fixture
def authenticated_client(client, mock_is_enrollment_active, mock_check_rate_limit):
    """A TestClient that already sends a valid JWT as the api_key."""
    client.headers["Authorization"] = f"Bearer {make_token()}"
    return client


@pytest.fixture
def mock_openai_create(monkeypatch):
    """Replace the OpenAI chat completions call with an AsyncMock.

    Tests configure `mock.return_value` or `mock.side_effect` to control
    what the "OpenAI API" hands back, without ever making a real call.
    """
    mock = AsyncMock()
    monkeypatch.setattr(openai_client.chat.completions, "create", mock)
    return mock


@pytest.fixture
def mock_anthropic_create(monkeypatch):
    """Replace the Anthropic Messages call with an AsyncMock.

    Tests configure `mock.return_value` or `mock.side_effect` to control
    what the "Anthropic API" hands back, without ever making a real call.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Used to replace the messages method of the shared client.

    Returns
    -------
    AsyncMock
        The mock that stands in for the Messages call.
    """
    mock = AsyncMock()
    monkeypatch.setattr(anthropic_client.messages, "create", mock)
    return mock


@pytest.fixture
def proxy_events(caplog):
    """Collect the structured events the proxy logged during the test.

    Parameters
    ----------
    caplog : pytest.LogCaptureFixture
        Pytest fixture that captures the log records.

    Returns
    -------
    callable
        Returns the events logged so far, each one parsed into a dict.
    """
    caplog.set_level(logging.INFO, logger="pgl_proxy")

    def collect():
        return [
            json.loads(record.getMessage())
            for record in caplog.records
            if record.name == "pgl_proxy"
        ]

    return collect
