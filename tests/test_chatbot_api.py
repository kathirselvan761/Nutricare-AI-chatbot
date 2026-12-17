
import pytest

from fastapi.testclient import TestClient
from main import app
from chatbot.routes import gemini_service


client = TestClient(app)

CHAT_URL = "/api/v1/chatbot/chat"
HEALTH_URL = "/api/v1/chatbot/health"


# TEST 1 - Root endpoint
def test_root():

    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


# TEST 2 - Health endpoint
def test_health():

    response = client.get(HEALTH_URL)

    assert response.status_code == 200
    assert response.json()["status"] == "running"


# TEST 3 - Normal medical question
def test_medical_question(monkeypatch):

    monkeypatch.setattr(
        gemini_service,
        "generate_response",
        lambda message: "Diabetes is a chronic condition."
    )

    response = client.post(
        CHAT_URL,
        json={
            "message": "What is type 2 diabetes?"
        }
    )

    data = response.json()

    assert response.status_code == 200
    assert data["success"] is True
    assert data["emergency"] is False
    assert data["response_type"] == "medical_guidance"
    assert data["response"]


# TEST 4 - Emergency safety
@pytest.mark.parametrize("message", [
    "I have severe chest pain",
    "I have difficulty breathing",
    "I am unconscious",
    "I have severe bleeding",
    "எனக்கு நெஞ்சு வலி",
    "nenju vali iruku"
])
def test_emergency_detection(message, monkeypatch):

    def blocked_api_call(*args, **kwargs):
        pytest.fail(
            "Emergency must not call Gemini API"
        )

    monkeypatch.setattr(
        gemini_service,
        "generate_response",
        blocked_api_call
    )

    response = client.post(
        CHAT_URL,
        json={"message": message}
    )

    data = response.json()

    assert response.status_code == 200
    assert data["success"] is True
    assert data["emergency"] is True
    assert data["model"] == "rule-based-safety"
    assert data["response_type"] == "emergency"
    assert "112" in data["response"]


# TEST 5 - Empty message
def test_empty_message():

    response = client.post(
        CHAT_URL,
        json={"message": ""}
    )

    assert response.status_code == 422


# TEST 6 - Whitespace message
def test_whitespace_message():

    response = client.post(
        CHAT_URL,
        json={"message": "   "}
    )

    assert response.status_code == 422


# TEST 7 - Missing message
def test_missing_message():

    response = client.post(
        CHAT_URL,
        json={}
    )

    assert response.status_code == 422


# TEST 8 - Invalid message type
def test_invalid_message_type():

    response = client.post(
        CHAT_URL,
        json={"message": 12345}
    )

    assert response.status_code == 422


# TEST 9 - Maximum message length
def test_long_message():

    response = client.post(
        CHAT_URL,
        json={"message": "A" * 3001}
    )

    assert response.status_code == 422


# TEST 10 - Gemini API failure
def test_gemini_failure(monkeypatch):

    def mock_failure(message):
        raise RuntimeError("Simulated API failure")

    monkeypatch.setattr(
        gemini_service,
        "generate_response",
        mock_failure
    )

    response = client.post(
        CHAT_URL,
        json={"message": "Explain diabetes"}
    )

    assert response.status_code == 502


# TEST 11 - Gemini quota limit
def test_rate_limit(monkeypatch):

    class MockRateLimitError(Exception):
        code = 429

    def mock_rate_limit(message):
        raise MockRateLimitError()

    monkeypatch.setattr(
        gemini_service,
        "generate_response",
        mock_rate_limit
    )

    response = client.post(
        CHAT_URL,
        json={"message": "Explain hypertension"}
    )

    assert response.status_code == 429


# TEST 12 - Gemini model unavailable
def test_model_unavailable(monkeypatch):

    class MockModelError(Exception):
        code = 404

    def mock_model_error(message):
        raise MockModelError()

    monkeypatch.setattr(
        gemini_service,
        "generate_response",
        mock_model_error
    )

    response = client.post(
        CHAT_URL,
        json={"message": "Explain MASLD"}
    )

    assert response.status_code == 503
