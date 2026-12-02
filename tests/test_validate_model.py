import logging

import pytest
from fastapi import HTTPException

from app.policies.models import ALLOWED_MODELS, RECOMMENDED_MODELS, validate_model


@pytest.mark.parametrize("model_name", sorted(ALLOWED_MODELS))
def test_allowed_models_pass_validation(model_name):
    validate_model(model_name)  # should not raise


@pytest.mark.parametrize("model_name", [None, ""])
def test_missing_model_raises_400(model_name):
    with pytest.raises(HTTPException) as exc_info:
        validate_model(model_name)

    assert exc_info.value.status_code == 400


def test_disallowed_model_raises_403():
    with pytest.raises(HTTPException) as exc_info:
        validate_model("gpt-4")

    assert exc_info.value.status_code == 403
    assert "gpt-4" in exc_info.value.detail


@pytest.mark.parametrize("model_name", sorted(RECOMMENDED_MODELS))
def test_recommended_models_are_allowed_without_warning(model_name, caplog):
    with caplog.at_level(logging.WARNING, logger="app.policies.models"):
        validate_model(model_name)

    assert not [record for record in caplog.records if "obsolete" in record.getMessage()]


def test_new_luna_models_are_on_the_allowlist():
    assert {"gpt-5.6-luna", "gpt-6-luna"} <= ALLOWED_MODELS


def test_obsolete_model_is_allowed_but_logs_a_warning(caplog):
    with caplog.at_level(logging.WARNING, logger="app.policies.models"):
        validate_model("gpt-4o-mini")

    messages = [record.getMessage() for record in caplog.records]
    assert any("gpt-4o-mini" in message and "obsolete" in message for message in messages)
