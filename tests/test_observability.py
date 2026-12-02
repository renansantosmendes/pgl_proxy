import logging
import time

import pytest
from conftest import ACTIVE_REGISTRATION_NUMBER, make_token

from app.limits import RATE_LIMIT_MAX_REQUESTS
from app.observability import (
    HANDLER_MARK,
    LOGGER_NAME,
    configure_logging,
    elapsed_ms,
    log_event,
    resolve_log_level,
)


@pytest.fixture
def restore_logger():
    """Put the proxy logger back the way it was after the test.

    Yields
    ------
    logging.Logger
        The proxy logger, whose level and handlers the test may change.
    """
    logger = logging.getLogger(LOGGER_NAME)
    level = logger.level
    handlers = list(logger.handlers)
    yield logger
    logger.setLevel(level)
    for handler in list(logger.handlers):
        if handler not in handlers:
            logger.removeHandler(handler)


def test_resolve_log_level_ignores_letter_case():
    assert resolve_log_level("warning") == logging.WARNING
    assert resolve_log_level(" Debug ") == logging.DEBUG


def test_unknown_log_level_falls_back_to_info():
    assert resolve_log_level("verbose") == logging.INFO


def test_configure_logging_reads_the_level_from_the_environment(restore_logger):
    configure_logging({"LOG_LEVEL": "ERROR"})

    assert restore_logger.level == logging.ERROR


def test_configure_logging_defaults_to_info(restore_logger):
    configure_logging({})

    assert restore_logger.level == logging.INFO


def test_configure_logging_installs_a_single_handler(restore_logger):
    configure_logging({})
    configure_logging({})

    marked = [handler for handler in restore_logger.handlers if getattr(handler, HANDLER_MARK, False)]
    assert len(marked) == 1


def test_log_event_writes_a_json_object_with_the_event_fields(proxy_events):
    log_event("test.event", logging.WARNING, registration_number="20230001", count=2)

    event = proxy_events()[-1]
    assert event["event"] == "test.event"
    assert event["level"] == "WARNING"
    assert event["registration_number"] == "20230001"
    assert event["count"] == 2
    assert "timestamp" in event


def test_elapsed_ms_is_a_non_negative_number():
    assert elapsed_ms(time.perf_counter()) >= 0


def test_health_request_is_logged_without_its_query_string(client, proxy_events):
    client.get("/health?token=QUERY-SECRET-123")

    completed = [event for event in proxy_events() if event["event"] == "request.completed"]
    assert completed[-1]["method"] == "GET"
    assert completed[-1]["path"] == "/health"
    assert completed[-1]["status_code"] == 200
    assert "duration_ms" in completed[-1]
    assert "QUERY-SECRET-123" not in str(proxy_events())


def test_rejected_request_logs_the_error_type_and_status(client, proxy_events):
    client.post("/v1/chat/completions", json={"model": "gpt-4o-mini", "messages": []})

    rejected = [event for event in proxy_events() if event["event"] == "request.rejected"]
    assert rejected[-1]["error"] == "AuthenticationError"
    assert rejected[-1]["status_code"] == 401
    assert rejected[-1]["path"] == "/v1/chat/completions"


def test_invalid_token_value_is_never_logged(client, proxy_events):
    client.headers["Authorization"] = "Bearer SECRET-TOKEN-VALUE"
    client.post("/v1/chat/completions", json={"model": "gpt-4o-mini", "messages": []})

    assert "SECRET-TOKEN-VALUE" not in str(proxy_events())


def test_inactive_registration_number_logs_an_auth_denial(
    client, mock_is_enrollment_active, proxy_events
):
    client.headers["Authorization"] = f"Bearer {make_token('00000000')}"
    client.post("/v1/chat/completions", json={"model": "gpt-4o-mini", "messages": []})

    denied = [event for event in proxy_events() if event["event"] == "auth.denied"]
    assert denied[-1]["registration_number"] == "00000000"
    assert denied[-1]["reason"] == "unknown_or_inactive"


def test_exhausted_quota_logs_the_student_and_the_limit(
    authenticated_client, mock_check_rate_limit, proxy_events
):
    mock_check_rate_limit.return_value = False

    authenticated_client.post(
        "/v1/chat/completions", json={"model": "gpt-4o-mini", "messages": []}
    )

    exceeded = [event for event in proxy_events() if event["event"] == "quota.exceeded"]
    assert exceeded[-1]["registration_number"] == ACTIVE_REGISTRATION_NUMBER
    assert exceeded[-1]["kind"] == "chat"
    assert exceeded[-1]["max_requests"] == RATE_LIMIT_MAX_REQUESTS
    assert exceeded[-1]["level"] == "WARNING"
