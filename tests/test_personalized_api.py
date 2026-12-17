
import pytest

from fastapi.testclient import TestClient
from main import app

from chatbot import personalized_routes


client = TestClient(app)

API_URL = "/api/v1/chatbot/personalized"


# TEST 1 - Personalized response
def test_personalized_api(monkeypatch):

    def mock_response(message, profile):

        assert profile.bmi == 28.37

        return {
            "success": True,
            "personalized": True,
            "emergency": False,
            "response": "Your BMI is 28.37."
        }

    monkeypatch.setattr(
        personalized_routes.personalized_service,
        "generate_response",
        mock_response
    )

    response = client.post(
        API_URL,
        json={"message": "What is my current BMI?"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["personalized"] is True
    assert data["emergency"] is False
    assert data["response_type"] == "personalized_guidance"
    assert data["profile_source"] == "synthetic_test_profile"
    assert "28.37" in data["response"]
    assert data["disclaimer"]


# TEST 2 - Emergency bypass
@pytest.mark.parametrize(
    "message",
    [
        "I have severe chest pain",
        "I have difficulty breathing",
        "I have severe bleeding",
        "nenju vali iruku",
        "எனக்கு நெஞ்சு வலி"
    ]
)
def test_emergency_api(monkeypatch, message):

    def blocked_call(*args, **kwargs):

        pytest.fail(
            "Emergency must bypass profile and AI service"
        )

    monkeypatch.setattr(
        personalized_routes,
        "load_sample_profile",
        blocked_call
    )

    monkeypatch.setattr(
        personalized_routes.personalized_service,
        "generate_response",
        blocked_call
    )

    response = client.post(
        API_URL,
        json={"message": message}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["success"] is True
    assert data["emergency"] is True
    assert data["personalized"] is False
    assert data["model"] == "rule-based-safety"
    assert data["response_type"] == "emergency"
    assert "112" in data["response"]


# TEST 3 - Invalid request validation
@pytest.mark.parametrize(
    "payload",
    [
        {"message": ""},
        {"message": "   "},
        {},
        {"message": 12345},
        {"message": "A" * 3001}
    ]
)
def test_invalid_request(payload):

    response = client.post(
        API_URL,
        json=payload
    )

    assert response.status_code == 422


# TEST 4 - Missing synthetic profile
def test_missing_profile(monkeypatch, tmp_path):

    monkeypatch.setattr(
        personalized_routes,
        "SAMPLE_PROFILE_PATH",
        tmp_path / "missing_profile.json"
    )

    response = client.post(
        API_URL,
        json={"message": "Suggest breakfast foods"}
    )

    assert response.status_code == 503


# TEST 5 - Invalid synthetic profile
def test_invalid_profile(monkeypatch, tmp_path):

    invalid_file = tmp_path / "invalid_profile.json"

    invalid_file.write_text(
        '{"age": 10}',
        encoding="utf-8"
    )

    monkeypatch.setattr(
        personalized_routes,
        "SAMPLE_PROFILE_PATH",
        invalid_file
    )

    response = client.post(
        API_URL,
        json={"message": "Suggest breakfast foods"}
    )

    assert response.status_code == 503


# TEST 6 - Gemini failure
def test_gemini_failure(monkeypatch):

    def mock_failure(*args, **kwargs):

        raise RuntimeError("Simulated API failure")

    monkeypatch.setattr(
        personalized_routes.personalized_service,
        "generate_response",
        mock_failure
    )

    response = client.post(
        API_URL,
        json={"message": "Explain diabetes"}
    )

    assert response.status_code == 502


# TEST 7 - Gemini quota exceeded
def test_rate_limit(monkeypatch):

    class MockRateLimitError(Exception):
        code = 429

    def mock_failure(*args, **kwargs):

        raise MockRateLimitError()

    monkeypatch.setattr(
        personalized_routes.personalized_service,
        "generate_response",
        mock_failure
    )

    response = client.post(
        API_URL,
        json={"message": "Explain hypertension"}
    )

    assert response.status_code == 429


# TEST 8 - Gemini service unavailable
@pytest.mark.parametrize(
    "error_code",
    [401, 403, 404]
)
def test_service_unavailable(
    monkeypatch,
    error_code
):

    class MockAPIError(Exception):

        def __init__(self):
            self.code = error_code

    def mock_failure(*args, **kwargs):

        raise MockAPIError()

    monkeypatch.setattr(
        personalized_routes.personalized_service,
        "generate_response",
        mock_failure
    )

    response = client.post(
        API_URL,
        json={"message": "Explain MASLD"}
    )

    assert response.status_code == 503


# TEST 9 - Combined context limit
def test_context_limit(monkeypatch):

    def mock_failure(*args, **kwargs):

        raise ValueError("Combined context too long")

    monkeypatch.setattr(
        personalized_routes.personalized_service,
        "generate_response",
        mock_failure
    )

    response = client.post(
        API_URL,
        json={"message": "A" * 3000}
    )

    assert response.status_code == 422
