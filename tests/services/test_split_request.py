import json

import httpx2
from anthropic import AsyncAnthropic

from app.services.messages import SDK_NAMED_ARGUMENTS, split_request

MESSAGE_RESPONSE = {
    "id": "msg_test",
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}


def test_named_arguments_come_from_the_sdk_signature():
    assert {"model", "messages", "max_tokens", "stream", "thinking", "tools"} <= SDK_NAMED_ARGUMENTS
    assert "temperature" not in SDK_NAMED_ARGUMENTS


def test_sdk_fields_stay_as_named_arguments():
    payload = {"model": "claude-haiku-5-5", "max_tokens": 64, "messages": [], "stream": True}

    assert split_request(payload) == payload


def test_fields_the_sdk_does_not_name_go_to_extra_body():
    payload = {
        "model": "claude-haiku-5-5",
        "max_tokens": 64,
        "messages": [],
        "temperature": 0.2,
        "top_p": 0.9,
        "top_k": 40,
    }

    split = split_request(payload)

    assert split["model"] == "claude-haiku-5-5"
    assert "temperature" not in split
    assert split["extra_body"] == {"temperature": 0.2, "top_p": 0.9, "top_k": 40}


async def test_temperature_reaches_the_anthropic_request_body():
    captured = {}

    async def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx2.Response(200, json=MESSAGE_RESPONSE)

    client = AsyncAnthropic(
        api_key="sk-ant-test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
    )
    payload = {
        "model": "claude-haiku-5-5",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "oi"}],
        "temperature": 0.2,
    }

    await client.messages.create(**split_request(payload), metadata={"user_id": "20230001"})

    assert captured["body"]["temperature"] == 0.2
    assert captured["body"]["metadata"] == {"user_id": "20230001"}
    assert captured["body"]["model"] == "claude-haiku-5-5"
