from app.services.messages import collect_stream_event, usage_details


def test_usage_details_maps_anthropic_tokens_to_input_and_output():
    assert usage_details({"input_tokens": 12, "output_tokens": 5}) == {"input": 12, "output": 5}


def test_usage_details_is_none_without_usage():
    assert usage_details(None) is None
    assert usage_details({}) is None


def test_collect_stream_event_gathers_text_deltas():
    text_parts = []
    usage = {}

    collect_stream_event(
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Ola"}},
        text_parts,
        usage,
    )
    collect_stream_event(
        {"type": "content_block_delta", "delta": {"type": "input_json_delta", "partial_json": "{}"}},
        text_parts,
        usage,
    )

    assert text_parts == ["Ola"]


def test_collect_stream_event_merges_usage_from_start_and_delta():
    text_parts = []
    usage = {}

    collect_stream_event(
        {"type": "message_start", "message": {"usage": {"input_tokens": 12}}},
        text_parts,
        usage,
    )
    collect_stream_event({"type": "message_delta", "usage": {"output_tokens": 3}}, text_parts, usage)

    assert usage == {"input_tokens": 12, "output_tokens": 3}
    assert not text_parts
