
import json
import pytest

from pathlib import Path
from chatbot.config import MAX_MESSAGE_LENGTH
from chatbot.patient_context import PatientProfile

from chatbot.personalized_service import (
    PersonalizedChatbotService
)


@pytest.fixture
def profile():

    base_dir = Path(__file__).resolve().parent.parent

    sample_file = (
        base_dir /
        "sample_data" /
        "sample_patient.json"
    )

    with open(sample_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    return PatientProfile(**data)


@pytest.fixture
def service():

    return PersonalizedChatbotService()


# TEST 1 - Personalized response
def test_personalized_response(
    service, profile, monkeypatch
):

    monkeypatch.setattr(
        service.gemini_service,
        "generate_response",
        lambda prompt: "Synthetic personalized response."
    )

    result = service.generate_response(
        "Suggest breakfast foods.",
        profile
    )

    assert result["success"] is True
    assert result["personalized"] is True
    assert result["emergency"] is False
    assert result["response"]


# TEST 2 - Patient context transmission
def test_patient_context_transmission(
    service, profile, monkeypatch
):

    def mock_response(prompt):

        assert "28.37" in prompt
        assert "type_2_diabetes" in prompt
        assert "hypertension" in prompt
        assert "vegetarian" in prompt
        assert "peanuts" in prompt
        assert "summer" in prompt

        assert "Suggest breakfast foods." in prompt

        return "Context verified."

    monkeypatch.setattr(
        service.gemini_service,
        "generate_response",
        mock_response
    )

    result = service.generate_response(
        "Suggest breakfast foods.",
        profile
    )

    assert result["success"] is True


# TEST 3 - Emergency safety bypass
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
def test_emergency_bypass(
    service, profile, monkeypatch, message
):

    def blocked_api_call(*args, **kwargs):

        pytest.fail(
            "Emergency must not call Gemini API"
        )

    monkeypatch.setattr(
        service.gemini_service,
        "generate_response",
        blocked_api_call
    )

    result = service.generate_response(
        message,
        profile
    )

    assert result["success"] is True
    assert result["emergency"] is True
    assert result["personalized"] is False
    assert "112" in result["response"]


# TEST 4 - Empty message
def test_empty_message(service, profile):

    with pytest.raises(ValueError):

        service.generate_response(
            "",
            profile
        )


# TEST 5 - Whitespace message
def test_whitespace_message(service, profile):

    with pytest.raises(ValueError):

        service.generate_response(
            "    ",
            profile
        )


# TEST 6 - Long message
def test_long_message(service, profile):

    with pytest.raises(ValueError):

        service.generate_response(
            "A" * (MAX_MESSAGE_LENGTH + 1),
            profile
        )


# TEST 7 - Combined prompt limit
def test_combined_prompt_limit(
    service, profile, monkeypatch
):

    def blocked_api_call(*args, **kwargs):

        pytest.fail(
            "Oversized prompt must not call Gemini"
        )

    monkeypatch.setattr(
        service.gemini_service,
        "generate_response",
        blocked_api_call
    )

    with pytest.raises(
        ValueError,
        match="Combined patient context exceeds input limit"
    ):

        service.generate_response(
            "A" * MAX_MESSAGE_LENGTH,
            profile
        )


# TEST 8 - Empty Gemini response
@pytest.mark.parametrize(
    "mock_answer",
    ["", "   ", None]
)
def test_empty_gemini_response(
    service, profile, monkeypatch, mock_answer
):

    monkeypatch.setattr(
        service.gemini_service,
        "generate_response",
        lambda prompt: mock_answer
    )

    with pytest.raises(RuntimeError):

        service.generate_response(
            "Suggest suitable foods.",
            profile
        )


# TEST 9 - Gemini API failure
def test_gemini_failure(
    service, profile, monkeypatch
):

    def mock_failure(prompt):

        raise RuntimeError(
            "Simulated Gemini API failure"
        )

    monkeypatch.setattr(
        service.gemini_service,
        "generate_response",
        mock_failure
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated Gemini API failure"
    ):

        service.generate_response(
            "Explain diabetes.",
            profile
        )


# TEST 10 - Language context
@pytest.mark.parametrize(
    "language",
    ["english", "tamil", "tanglish"]
)
def test_language_context(
    service, profile, monkeypatch, language
):

    updated_profile = profile.model_copy(
        update={"language": language}
    )

    def mock_response(prompt):

        assert f'"language": "{language}"' in prompt

        return "Language context verified."

    monkeypatch.setattr(
        service.gemini_service,
        "generate_response",
        mock_response
    )

    result = service.generate_response(
        "Suggest breakfast.",
        updated_profile
    )

    assert result["success"] is True
    assert result["personalized"] is True
