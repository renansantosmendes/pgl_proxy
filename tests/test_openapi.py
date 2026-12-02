import pytest

from app.api.openapi import OPENAPI_TAGS

PROTECTED_PATHS = [
    "/v1/chat/completions",
    "/v1/embeddings",
    "/v1/messages",
    "/v1/messages/count_tokens",
]
ALL_OPERATIONS = [
    ("post", "/v1/chat/completions"),
    ("post", "/v1/embeddings"),
    ("post", "/v1/messages"),
    ("post", "/v1/messages/count_tokens"),
    ("get", "/health"),
]


@pytest.fixture
def schema(client):
    """Return the OpenAPI schema served by the application.

    Parameters
    ----------
    client : TestClient
        Test client of the application.

    Returns
    -------
    dict
        The parsed ``/openapi.json`` document.
    """
    response = client.get("/openapi.json")
    assert response.status_code == 200
    return response.json()


def test_swagger_ui_is_served(client):
    response = client.get("/docs")

    assert response.status_code == 200
    assert "swagger-ui" in response.text


def test_every_endpoint_is_documented(schema):
    for method, path in ALL_OPERATIONS:
        assert method in schema["paths"][path]


@pytest.mark.parametrize(("method", "path"), ALL_OPERATIONS)
def test_every_operation_has_summary_and_description(schema, method, path):
    operation = schema["paths"][path][method]

    assert operation["summary"].strip()
    assert len(operation["description"].strip()) > 40


@pytest.mark.parametrize(("method", "path"), ALL_OPERATIONS)
def test_every_operation_has_a_tag_from_the_tag_list(schema, method, path):
    known_tags = {tag["name"] for tag in OPENAPI_TAGS}
    operation = schema["paths"][path][method]

    assert operation["tags"]
    assert set(operation["tags"]) <= known_tags


def test_api_declares_both_authentication_schemes(schema):
    schemes = schema["components"]["securitySchemes"]

    assert schemes["BearerAuth"]["type"] == "http"
    assert schemes["BearerAuth"]["scheme"] == "bearer"
    assert schemes["ApiKeyAuth"]["type"] == "apiKey"
    assert schemes["ApiKeyAuth"]["in"] == "header"
    assert schemes["ApiKeyAuth"]["name"] == "x-api-key"


@pytest.mark.parametrize("path", PROTECTED_PATHS)
def test_protected_endpoints_accept_either_scheme(schema, path):
    security = schema["paths"][path]["post"]["security"]

    assert {"BearerAuth": []} in security
    assert {"ApiKeyAuth": []} in security


def test_health_is_public(schema):
    assert "security" not in schema["paths"]["/health"]["get"]


@pytest.mark.parametrize("path", PROTECTED_PATHS)
def test_protected_endpoints_document_their_error_responses(schema, path):
    responses = schema["paths"][path]["post"]["responses"]

    for status_code in ("400", "401", "403", "413", "429"):
        assert status_code in responses
        assert responses[status_code]["description"]


@pytest.mark.parametrize("path", PROTECTED_PATHS)
def test_error_responses_use_the_error_detail_model(schema, path):
    unauthorized = schema["paths"][path]["post"]["responses"]["401"]

    schema_ref = unauthorized["content"]["application/json"]["schema"]["$ref"]
    assert schema_ref.endswith("/ErrorDetail")


@pytest.mark.parametrize(
    ("path", "expected_examples"),
    [
        ("/v1/chat/completions", {"simple", "streaming"}),
        ("/v1/embeddings", {"single", "batch"}),
        ("/v1/messages", {"simple", "with_system", "streaming"}),
    ],
)
def test_request_bodies_carry_examples(schema, path, expected_examples):
    body = schema["paths"][path]["post"]["requestBody"]["content"]["application/json"]

    assert set(body["examples"]) == expected_examples


def test_messages_documents_the_event_stream_example(schema):
    success = schema["paths"]["/v1/messages"]["post"]["responses"]["200"]

    assert "text/event-stream" in success["content"]
    assert "event: message_start" in success["content"]["text/event-stream"]["example"]


def test_chat_documents_the_done_marker_in_its_stream_example(schema):
    success = schema["paths"]["/v1/chat/completions"]["post"]["responses"]["200"]

    assert "[DONE]" in success["content"]["text/event-stream"]["example"]


def test_error_detail_example_has_no_secret_like_values(schema):
    error_model = schema["components"]["schemas"]["ErrorDetail"]
    example = error_model["example"]["detail"]

    assert "sk-" not in example
    assert "Bearer" not in example
