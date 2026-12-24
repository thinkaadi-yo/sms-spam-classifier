
import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch
from api.app.main import app
from api.app.main import limiter


@pytest.fixture
def client():
    limiter.reset()

    with TestClient(app) as test_client:
        yield test_client

    limiter.reset()


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["message"] == (
        "SMS Spam Classifier API is running"
    )


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert response.json()["model_loaded"] is True


def test_spam_prediction(client):
    response = client.post(
        "/predict",
        json={
            "message": "Congratulations! You won a free iPhone. Claim now!"
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == "spam"
    assert result["is_spam"] is True
    assert isinstance(result["decision_score"], float)


def test_ham_prediction(client):
    response = client.post(
        "/predict",
        json={
            "message": "Hey, are we meeting for lunch today?"
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] == "ham"
    assert result["is_spam"] is False


def test_empty_message_rejected(client):
    response = client.post(
        "/predict",
        json={"message": ""},
    )

    assert response.status_code == 422


def test_missing_message_rejected(client):
    response = client.post(
        "/predict",
        json={},
    )

    assert response.status_code == 422


def test_oversized_message_rejected(client):
    response = client.post(
        "/predict",
        json={"message": "A" * 5001},
    )

    assert response.status_code == 422


def test_prediction_internal_error(client):
    with patch(
        "api.app.main.predictor.predict",
        side_effect=RuntimeError("Simulated model failure"),
    ):
        response = client.post(
            "/predict",
            json={"message": "Hello, how are you?"},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "An internal prediction error occurred."
    )


def test_prediction_model_not_loaded(client):
    with patch(
        "api.app.main.predictor.pipeline",
        None,
    ):
        response = client.post(
            "/predict",
            json={"message": "Hello, how are you?"},
        )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "An internal prediction error occurred."
    )


def test_whitespace_only_message_rejected(client):
    response = client.post(
        "/predict",
        json={"message": "     "},
    )

    assert response.status_code == 422


def test_unexpected_fields_rejected(client):
    response = client.post(
        "/predict",
        json={
            "message": "Hello",
            "admin": True,
        },
    )

    assert response.status_code == 422


def test_message_whitespace_is_stripped(client):
    response = client.post(
        "/predict",
        json={"message": "  Hello, how are you?  "},
    )

    assert response.status_code == 200
    assert response.json()["prediction"] == "ham"


def test_request_body_too_large_rejected(client):
    response = client.post(
        "/predict",
        content=b'{"message":"' + b"A" * (16 * 1024) + b'"}',
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 413
    assert response.json()["detail"] == "Request body too large."


def test_normal_request_accepted(client):
    from unittest.mock import patch

    # This test will be replaced with a streaming request test
    # if the test client buffers the request body.
    response = client.post(
        "/predict",
        json={"message": "Hello"},
    )

    assert response.status_code == 200


def test_rate_limit_exceeded(client):
    responses = []

    for _ in range(11):
        response = client.post(
            "/predict",
            json={"message": "Hello, how are you?"},
        )
        responses.append(response.status_code)

    assert responses[:10] == [200] * 10
    assert responses[10] == 429


def test_rate_limit_is_independent_per_client(client):
    responses_a = []
    responses_b = []

    for _ in range(10):
        response = client.post(
            "/predict",
            json={"message": "Hello from user A"},
            headers={"X-Client-IP": "192.168.1.10"},
        )
        responses_a.append(response.status_code)

    response_b = client.post(
        "/predict",
        json={"message": "Hello from user B"},
        headers={"X-Client-IP": "192.168.1.20"},
    )
    responses_b.append(response_b.status_code)

    assert responses_a == [200] * 10
    assert responses_b == [200]
