import jwt
import pytest
from conftest import ACTIVE_REGISTRATION_NUMBER, make_token

from app.errors import AccessDeniedError, AuthenticationError
from app.services.authentication import (
    authenticate_bearer_token,
    decode_registration_number,
    extract_bearer_token,
)


@pytest.mark.parametrize("authorization", [None, "", "Token 123", "Bearer", "Bearer   "])
def test_missing_or_malformed_header_raises_authentication_error(authorization):
    with pytest.raises(AuthenticationError, match="Missing bearer token"):
        extract_bearer_token(authorization)


def test_bearer_token_is_extracted_without_prefix_and_spaces():
    assert extract_bearer_token("bearer  abc.def.ghi ") == "abc.def.ghi"


def test_garbage_token_raises_authentication_error():
    with pytest.raises(AuthenticationError, match="Invalid token"):
        decode_registration_number("not-a-real-jwt")


def test_expired_token_raises_authentication_error():
    expired = make_token(expires_in=-3600)

    with pytest.raises(AuthenticationError, match="Token expired"):
        decode_registration_number(expired)


def test_token_signed_with_wrong_secret_raises_authentication_error():
    bad_token = jwt.encode(
        {"sub": ACTIVE_REGISTRATION_NUMBER, "exp": 9999999999},
        "another-test-secret-at-least-32-bytes-long",
        algorithm="HS256",
    )

    with pytest.raises(AuthenticationError, match="Invalid token"):
        decode_registration_number(bad_token)


def test_token_without_subject_raises_authentication_error():
    token = jwt.encode({"exp": 9999999999}, "test-jwt-secret-at-least-32-bytes-long", algorithm="HS256")

    with pytest.raises(AuthenticationError, match="Invalid token"):
        decode_registration_number(token)


def test_decode_returns_the_subject_of_a_valid_token():
    assert decode_registration_number(make_token()) == ACTIVE_REGISTRATION_NUMBER


async def test_inactive_registration_number_raises_access_denied(mock_is_enrollment_active):
    with pytest.raises(AccessDeniedError, match="not recognized or inactive"):
        await authenticate_bearer_token(f"Bearer {make_token('00000000')}")


async def test_active_registration_number_is_returned(mock_is_enrollment_active):
    result = await authenticate_bearer_token(f"Bearer {make_token()}")

    assert result == ACTIVE_REGISTRATION_NUMBER
    mock_is_enrollment_active.assert_awaited_once_with(ACTIVE_REGISTRATION_NUMBER)
