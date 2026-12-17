
"""
NutriCare AI - Research Integration Schema Tests.

Tests:
- Request validation
- Routing consistency
- Research safety restrictions
- Individual and combined responses
- Unsupported responses
- JSON serialization

Offline synthetic research only.
"""

from copy import deepcopy

import pytest

from pydantic import ValidationError

from chatbot.ml_research_schemas import (
    ResearchChatRequest,
    ResearchRoutingResult,
    ResearchSafetyStatus,
    ResearchChatResponse,
    UnsupportedResearchResponse,
    RESEARCH_DISCLAIMER,
    MAX_RESEARCH_QUESTION_LENGTH,
)

from chatbot.ml_research_provider import (
    OfflineSyntheticPredictionProvider,
)

from chatbot.ml_explanation_engine import (
    MLExplanationEngine,
)


# ==========================================================
# TEST CONFIGURATION
# ==========================================================

MODEL_INTENTS = {
    "food_recommendation": "food_explanation",
    "dietary_compliance": "compliance_explanation",
    "health_trend": "health_explanation",
    "all": "combined_explanation",
}


SAFETY_FLAGS = (
    "clinical_use_allowed",
    "patient_consumption_allowed",
    "feature_attribution_available",
    "full_leakage_clearance",
    "probability_calibration_verified",
    "patient_data_used",
    "gemini_used",
    "live_prediction_api_used",
)


# ==========================================================
# TEST FIXTURES
# ==========================================================

@pytest.fixture(scope="module")
def provider():

    return OfflineSyntheticPredictionProvider()


@pytest.fixture(scope="module")
def engine():

    return MLExplanationEngine()


@pytest.fixture(scope="module")
def explanations(provider, engine):

    results = {}

    for model_name in MODEL_INTENTS:

        prediction = provider.get_prediction(
            model_name
        )

        if model_name == "all":

            result = engine.explain_all(
                prediction,
                synthetic_data=True,
                patient_facing=False,
            )

        else:

            result = engine.explain_model(
                model_name,
                prediction,
                synthetic_data=True,
                patient_facing=False,
            )

        results[model_name] = result

    return results


@pytest.fixture
def valid_request():

    return {
        "question": "Explain food ordering prediction",
        "synthetic_data": True,
    }


@pytest.fixture
def valid_food_response(explanations):

    explanation = explanations[
        "food_recommendation"
    ]

    return ResearchChatResponse(
        question="Explain food ordering prediction",
        intent="food_explanation",
        model_name="food_recommendation",
        response=explanation.summary,
        explanation=explanation,
    )


@pytest.fixture
def valid_combined_response(explanations):

    explanation = explanations["all"]

    return ResearchChatResponse(
        question="Explain all models",
        intent="combined_explanation",
        model_name="all",
        response=explanation.summary,
        explanation=explanation,
    )


# ==========================================================
# VALID REQUEST TESTS
# ==========================================================

def test_valid_research_request(valid_request):

    result = ResearchChatRequest.model_validate(
        valid_request
    )

    assert result.synthetic_data is True

    assert result.patient_facing is False

    assert result.model_name is None


@pytest.mark.parametrize(
    "model_name",
    [
        "food_recommendation",
        "dietary_compliance",
        "health_trend",
        "all",
        None,
    ],
)
def test_valid_model_selection(
    valid_request,
    model_name,
):

    valid_request["model_name"] = model_name

    result = ResearchChatRequest.model_validate(
        valid_request
    )

    assert result.model_name == model_name


@pytest.mark.parametrize(
    "question",
    [
        "Explain food ordering prediction",
        "Food model result sollu",
        "உணவு மாதிரி முடிவு",
        "Explain all models",
    ],
)
def test_supported_question_languages(question):

    result = ResearchChatRequest(
        question=question,
        synthetic_data=True,
    )

    assert result.question == question


def test_question_whitespace_removed():

    result = ResearchChatRequest(
        question="  Explain all models  ",
        synthetic_data=True,
    )

    assert result.question == "Explain all models"


def test_maximum_question_length():

    question = "a" * MAX_RESEARCH_QUESTION_LENGTH

    result = ResearchChatRequest(
        question=question,
        synthetic_data=True,
    )

    assert len(result.question) == (
        MAX_RESEARCH_QUESTION_LENGTH
    )


# ==========================================================
# INVALID REQUEST TESTS
# ==========================================================

@pytest.mark.parametrize(
    "question",
    [
        "",
        " ",
        "\n\t",
        None,
        123,
        True,
        [],
        {},
        "a" * (MAX_RESEARCH_QUESTION_LENGTH + 1),
    ],
)
def test_invalid_questions(
    valid_request,
    question,
):

    valid_request["question"] = question

    with pytest.raises(ValidationError):

        ResearchChatRequest.model_validate(
            valid_request
        )


@pytest.mark.parametrize(
    "value",
    [
        False,
        None,
        0,
        1,
        "true",
        "false",
        [],
        {},
    ],
)
def test_invalid_synthetic_confirmation(
    valid_request,
    value,
):

    valid_request["synthetic_data"] = value

    with pytest.raises(ValidationError):

        ResearchChatRequest.model_validate(
            valid_request
        )


@pytest.mark.parametrize(
    "value",
    [
        True,
        None,
        0,
        1,
        "false",
        "true",
        [],
        {},
    ],
)
def test_invalid_patient_facing_flag(
    valid_request,
    value,
):

    valid_request["patient_facing"] = value

    with pytest.raises(ValidationError):

        ResearchChatRequest.model_validate(
            valid_request
        )


@pytest.mark.parametrize(
    "model_name",
    [
        "",
        "unknown",
        "FOOD_RECOMMENDATION",
        "model1",
        1,
        True,
        [],
        {},
    ],
)
def test_invalid_model_names(
    valid_request,
    model_name,
):

    valid_request["model_name"] = model_name

    with pytest.raises(ValidationError):

        ResearchChatRequest.model_validate(
            valid_request
        )


@pytest.mark.parametrize(
    "field",
    [
        "question",
        "synthetic_data",
    ],
)
def test_missing_required_request_fields(
    valid_request,
    field,
):

    del valid_request[field]

    with pytest.raises(ValidationError):

        ResearchChatRequest.model_validate(
            valid_request
        )


@pytest.mark.parametrize(
    "field",
    [
        "patient_id",
        "patient_profile",
        "clinical_use_allowed",
        "access_token",
        "features",
        "prediction",
    ],
)
def test_unexpected_request_fields(
    valid_request,
    field,
):

    valid_request[field] = "not_allowed"

    with pytest.raises(ValidationError):

        ResearchChatRequest.model_validate(
            valid_request
        )


def test_request_is_frozen(valid_request):

    request = ResearchChatRequest.model_validate(
        valid_request
    )

    with pytest.raises(ValidationError):

        request.synthetic_data = False


# ==========================================================
# ROUTING RESULT TESTS
# ==========================================================

@pytest.mark.parametrize(
    "model_name,intent",
    list(MODEL_INTENTS.items()),
)
def test_valid_supported_routing(
    model_name,
    intent,
):

    result = ResearchRoutingResult(
        supported=True,
        intent=intent,
        model_name=model_name,
        reason="Approved research question.",
    )

    assert result.supported is True

    assert result.intent == intent

    assert result.model_name == model_name


def test_valid_unsupported_routing():

    result = ResearchRoutingResult(
        supported=False,
        intent="unsupported",
        model_name=None,
        reason="Unsupported research question.",
    )

    assert result.supported is False

    assert result.model_name is None


@pytest.mark.parametrize(
    "supported,intent,model_name",
    [
        (True, "unsupported", None),

        (True, "food_explanation", None),

        (True, "food_explanation", "health_trend"),

        (
            True,
            "compliance_explanation",
            "food_recommendation",
        ),

        (
            True,
            "health_explanation",
            "dietary_compliance",
        ),

        (
            True,
            "combined_explanation",
            "health_trend",
        ),

        (
            False,
            "food_explanation",
            "food_recommendation",
        ),

        (
            False,
            "unsupported",
            "all",
        ),
    ],
)
def test_inconsistent_routing_rejected(
    supported,
    intent,
    model_name,
):

    with pytest.raises(ValidationError):

        ResearchRoutingResult(
            supported=supported,
            intent=intent,
            model_name=model_name,
            reason="Invalid routing combination.",
        )


@pytest.mark.parametrize(
    "reason",
    [
        "",
        None,
        123,
        [],
        {},
    ],
)
def test_invalid_routing_reason(reason):

    with pytest.raises(ValidationError):

        ResearchRoutingResult(
            supported=False,
            intent="unsupported",
            reason=reason,
        )


# ==========================================================
# RESEARCH SAFETY TESTS
# ==========================================================

def test_default_research_safety():

    safety = ResearchSafetyStatus()

    assert safety.mode == "RESEARCH_ONLY"

    assert safety.audience == (
        "developer_research_only"
    )

    assert safety.synthetic_data is True

    for field in SAFETY_FLAGS:

        assert getattr(safety, field) is False


@pytest.mark.parametrize(
    "field",
    SAFETY_FLAGS,
)
@pytest.mark.parametrize(
    "value",
    [
        True,
        0,
        1,
        "false",
        None,
    ],
)
def test_unsafe_safety_flags(
    field,
    value,
):

    payload = ResearchSafetyStatus().model_dump()

    payload[field] = value

    with pytest.raises(ValidationError):

        ResearchSafetyStatus.model_validate(
            payload
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("mode", "CLINICAL"),

        ("mode", "PRODUCTION"),

        ("audience", "patient"),

        ("audience", "doctor"),

        ("synthetic_data", False),

        ("synthetic_data", 1),

        ("synthetic_data", "true"),

        ("synthetic_data", None),
    ],
)
def test_invalid_research_safety_configuration(
    field,
    value,
):

    payload = ResearchSafetyStatus().model_dump()

    payload[field] = value

    with pytest.raises(ValidationError):

        ResearchSafetyStatus.model_validate(
            payload
        )


def test_safety_schema_is_frozen():

    safety = ResearchSafetyStatus()

    with pytest.raises(ValidationError):

        safety.clinical_use_allowed = True


# ==========================================================
# SUCCESSFUL RESPONSE TESTS
# ==========================================================

@pytest.mark.parametrize(
    "model_name,intent",
    list(MODEL_INTENTS.items()),
)
def test_valid_research_responses(
    explanations,
    model_name,
    intent,
):

    explanation = explanations[model_name]

    response = ResearchChatResponse(
        question="Explain synthetic prediction",
        intent=intent,
        model_name=model_name,
        response=explanation.summary,
        explanation=explanation,
    )

    assert response.success is True

    assert response.status == "SUCCESS"

    assert response.intent == intent

    assert response.model_name == model_name

    assert response.prediction_source == (
        "offline_synthetic_fixture"
    )

    assert response.response == explanation.summary

    assert response.disclaimer == (
        RESEARCH_DISCLAIMER
    )

    assert response.safety.synthetic_data is True

    for field in SAFETY_FLAGS:

        assert getattr(
            response.safety,
            field,
        ) is False


def test_food_prediction_preserved(
    valid_food_response,
):

    assert (
        valid_food_response.explanation.predicted_class
        == 0
    )

    assert (
        valid_food_response.explanation.predicted_label
        == "not_ordered"
    )


def test_combined_model_count(
    valid_combined_response,
):

    assert (
        valid_combined_response.explanation.total_models
        == 3
    )

    assert (
        valid_combined_response
        .explanation.total_input_features
        == 50
    )


def test_combined_predictions_preserved(
    valid_combined_response,
):

    explanation = valid_combined_response.explanation

    assert (
        explanation.food_recommendation.predicted_label
        == "not_ordered"
    )

    assert (
        explanation.dietary_compliance.compliance_percentage
        == 73.51
    )

    assert (
        explanation.health_trend.predicted_label
        == "stable"
    )


# ==========================================================
# INVALID RESPONSE TESTS
# ==========================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("success", False),

        ("success", 1),

        ("success", "true"),

        ("status", "FAILED"),

        ("status", "UNSUPPORTED"),

        ("chatbot_name", "Unknown Assistant"),

        ("response_type", "medical_guidance"),

        ("question", ""),

        ("question", None),

        ("question", "a" * 1001),

        ("intent", "unsupported"),

        ("intent", "health_explanation"),

        ("model_name", "health_trend"),

        ("model_name", "all"),

        ("model_name", "unknown"),

        ("prediction_source", "live_prediction_api"),

        ("prediction_source", "patient_database"),

        ("response", ""),

        ("response", "This food is clinically recommended."),

        ("disclaimer", ""),

        ("disclaimer", "Clinically approved."),

        ("explanation", None),
    ],
)
def test_invalid_response_fields(
    valid_food_response,
    field,
    value,
):

    payload = valid_food_response.model_dump()

    payload[field] = value

    with pytest.raises(ValidationError):

        ResearchChatResponse.model_validate(
            payload
        )


@pytest.mark.parametrize(
    "field",
    [
        "question",
        "intent",
        "model_name",
        "response",
        "explanation",
    ],
)
def test_missing_required_response_fields(
    valid_food_response,
    field,
):

    payload = valid_food_response.model_dump()

    del payload[field]

    with pytest.raises(ValidationError):

        ResearchChatResponse.model_validate(
            payload
        )


@pytest.mark.parametrize(
    "field",
    [
        "patient_id",
        "patient_profile",
        "medical_diagnosis",
        "clinical_risk_score",
        "access_token",
    ],
)
def test_unexpected_response_fields(
    valid_food_response,
    field,
):

    payload = valid_food_response.model_dump()

    payload[field] = "not_allowed"

    with pytest.raises(ValidationError):

        ResearchChatResponse.model_validate(
            payload
        )


@pytest.mark.parametrize(
    "field",
    SAFETY_FLAGS,
)
def test_unsafe_response_safety(
    valid_food_response,
    field,
):

    payload = valid_food_response.model_dump()

    payload["safety"][field] = True

    with pytest.raises(ValidationError):

        ResearchChatResponse.model_validate(
            payload
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("clinical_use_allowed", True),

        ("patient_consumption_allowed", True),

        ("feature_attribution_available", True),

        ("probability_calibrated", True),

        ("nutritional_suitability_verified", True),

        ("mode", "CLINICAL"),

        ("audience", "patient"),
    ],
)
def test_unsafe_food_explanation(
    valid_food_response,
    field,
    value,
):

    payload = valid_food_response.model_dump()

    payload["explanation"][field] = value

    with pytest.raises(ValidationError):

        ResearchChatResponse.model_validate(
            payload
        )


@pytest.mark.parametrize(
    "model_name",
    [
        "food_recommendation",
        "dietary_compliance",
        "health_trend",
    ],
)
@pytest.mark.parametrize(
    "field",
    [
        "clinical_use_allowed",
        "patient_consumption_allowed",
        "feature_attribution_available",
    ],
)
def test_unsafe_nested_explanation(
    valid_combined_response,
    model_name,
    field,
):

    payload = valid_combined_response.model_dump()

    payload["explanation"][model_name][field] = True

    with pytest.raises(ValidationError):

        ResearchChatResponse.model_validate(
            payload
        )


def test_unsafe_health_leakage_claim(
    valid_combined_response,
):

    payload = valid_combined_response.model_dump()

    payload["explanation"]["health_trend"][
        "full_leakage_clearance"
    ] = True

    with pytest.raises(ValidationError):

        ResearchChatResponse.model_validate(
            payload
        )


def test_mismatched_explanation_type(
    valid_food_response,
    explanations,
):

    payload = valid_food_response.model_dump()

    payload["explanation"] = (
        explanations["health_trend"].model_dump()
    )

    payload["response"] = (
        explanations["health_trend"].summary
    )

    with pytest.raises(ValidationError):

        ResearchChatResponse.model_validate(
            payload
        )


def test_response_is_frozen(valid_food_response):

    with pytest.raises(ValidationError):

        valid_food_response.success = False


# ==========================================================
# UNSUPPORTED RESPONSE TESTS
# ==========================================================

def test_valid_unsupported_response():

    response = UnsupportedResearchResponse()

    assert response.success is False

    assert response.status == "UNSUPPORTED"

    assert response.intent == "unsupported"

    assert response.model_name is None

    assert response.explanation is None

    assert response.disclaimer == (
        RESEARCH_DISCLAIMER
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("success", True),

        ("success", 0),

        ("success", "false"),

        ("status", "SUCCESS"),

        ("response_type", "medical_guidance"),

        ("intent", "food_explanation"),

        ("model_name", "all"),

        ("explanation", {}),

        ("response", "Take this medicine."),

        ("disclaimer", "Clinically approved."),
    ],
)
def test_invalid_unsupported_response(
    field,
    value,
):

    payload = UnsupportedResearchResponse().model_dump()

    payload[field] = value

    with pytest.raises(ValidationError):

        UnsupportedResearchResponse.model_validate(
            payload
        )


@pytest.mark.parametrize(
    "field",
    SAFETY_FLAGS,
)
def test_unsafe_unsupported_response(field):

    payload = UnsupportedResearchResponse().model_dump()

    payload["safety"][field] = True

    with pytest.raises(ValidationError):

        UnsupportedResearchResponse.model_validate(
            payload
        )


# ==========================================================
# JSON SERIALIZATION TESTS
# ==========================================================

def test_request_json_roundtrip(valid_request):

    original = ResearchChatRequest.model_validate(
        valid_request
    )

    restored = ResearchChatRequest.model_validate_json(
        original.model_dump_json()
    )

    assert restored == original


def test_safety_json_roundtrip():

    original = ResearchSafetyStatus()

    restored = ResearchSafetyStatus.model_validate_json(
        original.model_dump_json()
    )

    assert restored == original


def test_food_response_json_roundtrip(
    valid_food_response,
):

    restored = ResearchChatResponse.model_validate_json(
        valid_food_response.model_dump_json()
    )

    assert restored == valid_food_response


def test_combined_response_json_roundtrip(
    valid_combined_response,
):

    restored = ResearchChatResponse.model_validate_json(
        valid_combined_response.model_dump_json()
    )

    assert restored == valid_combined_response


def test_unsupported_response_json_roundtrip():

    original = UnsupportedResearchResponse()

    restored = (
        UnsupportedResearchResponse.model_validate_json(
            original.model_dump_json()
        )
    )

    assert restored == original


@pytest.mark.parametrize(
    "schema",
    [
        ResearchChatRequest,
        ResearchRoutingResult,
        ResearchSafetyStatus,
        ResearchChatResponse,
        UnsupportedResearchResponse,
    ],
)
def test_json_schema_generation(schema):

    result = schema.model_json_schema()

    assert isinstance(result, dict)

    assert "properties" in result


# ==========================================================
# INPUT MUTATION PROTECTION
# ==========================================================

def test_request_input_unchanged(valid_request):

    original = deepcopy(valid_request)

    ResearchChatRequest.model_validate(
        valid_request
    )

    assert valid_request == original


def test_response_input_unchanged(
    valid_food_response,
):

    payload = valid_food_response.model_dump()

    original = deepcopy(payload)

    ResearchChatResponse.model_validate(
        payload
    )

    assert payload == original


def test_combined_response_input_unchanged(
    valid_combined_response,
):

    payload = valid_combined_response.model_dump()

    original = deepcopy(payload)

    ResearchChatResponse.model_validate(
        payload
    )

    assert payload == original
