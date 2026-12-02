import pytest

from app.errors import AccessDeniedError, InvalidRequestError
from app.policies.models import (
    ALLOWED_EMBEDDING_MODELS,
    ALLOWED_MODELS,
    RECOMMENDED_MODELS,
    validate_model,
)


@pytest.mark.parametrize("model_name", sorted(ALLOWED_MODELS))
def test_allowed_models_pass_validation(model_name):
    validate_model(model_name)


@pytest.mark.parametrize("model_name", [None, ""])
def test_missing_model_raises_invalid_request(model_name):
    with pytest.raises(InvalidRequestError, match="'model' is required"):
        validate_model(model_name)


def test_disallowed_model_raises_access_denied():
    with pytest.raises(AccessDeniedError, match="gpt-4"):
        validate_model("gpt-4")


def test_embedding_model_is_allowed_on_the_embeddings_allowlist():
    validate_model("text-embedding-3-small", ALLOWED_EMBEDDING_MODELS)


def test_chat_model_is_not_allowed_on_the_embeddings_allowlist():
    with pytest.raises(AccessDeniedError):
        validate_model("gpt-4o-mini", ALLOWED_EMBEDDING_MODELS)


@pytest.mark.parametrize("model_name", sorted(RECOMMENDED_MODELS))
def test_recommended_models_are_allowed_without_warning(model_name, proxy_events):
    validate_model(model_name)

    assert not [event for event in proxy_events() if event["event"] == "model.obsolete"]


def test_new_luna_models_are_on_the_allowlist():
    assert {"gpt-5.6-luna", "gpt-6-luna"} <= ALLOWED_MODELS


def test_obsolete_model_is_allowed_but_logs_a_warning(proxy_events):
    validate_model("gpt-4o-mini")

    events = [event for event in proxy_events() if event["event"] == "model.obsolete"]
    assert len(events) == 1
    assert events[0]["level"] == "WARNING"
    assert events[0]["model"] == "gpt-4o-mini"
