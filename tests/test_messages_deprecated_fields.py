from types import SimpleNamespace

import pytest
from conftest import ANTHROPIC_MESSAGE_PAYLOAD, make_messages_body

from app.policies.payloads import sanitize_messages_payload

DEPRECATED_FIELDS = ("temperature", "top_p", "top_k")


@pytest.mark.parametrize("field", DEPRECATED_FIELDS)
def test_deprecated_sampling_fields_are_not_forwarded(field):
    sanitized = sanitize_messages_payload(make_messages_body(**{field: 0.7}))

    assert field not in sanitized


def test_chat_langchain_default_temperature_does_not_reach_anthropic(
    authenticated_client, mock_anthropic_create, proxy_events
):
    mock_anthropic_create.return_value = SimpleNamespace(
        model_dump=lambda **_: dict(ANTHROPIC_MESSAGE_PAYLOAD)
    )

    response = authenticated_client.post("/v1/messages", json=make_messages_body(temperature=0.0))

    assert response.status_code == 200
    kwargs = mock_anthropic_create.await_args.kwargs
    assert "temperature" not in kwargs
    assert "extra_body" not in kwargs
    dropped = [event for event in proxy_events() if event["event"] == "request.fields_dropped"]
    assert dropped[-1]["fields"] == ["temperature"]
