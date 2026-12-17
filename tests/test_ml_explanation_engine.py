
"""
NutriCare AI - Combined ML Explanation Tests.

Uses previously verified synthetic prediction fixtures.
All tests run offline.
"""

import json
from copy import deepcopy

import pytest

from chatbot.ml_explanation_engine import (
    MLExplanationEngine,
)

from chatbot.ml_explanation_schemas import (
    CombinedExplanation,
    FoodExplanation,
    ComplianceExplanation,
    HealthExplanation,
)

from test_ml_explanation import (
    FOOD_PREDICTION,
    COMPLIANCE_PREDICTION,
    HEALTH_PREDICTION,
)


# ==========================================================
# TEST FIXTURES
# ==========================================================

@pytest.fixture(scope="module")
def engine():

    return MLExplanationEngine()


@pytest.fixture
def combined_prediction():

    return {
        "project": "NutriCare AI",
        "status": "SUCCESS",
        "mode": "RESEARCH_ONLY",
        "clinical_use_allowed": False,
        "patient_consumption_allowed": False,

        "food_recommendation": deepcopy(
            FOOD_PREDICTION
        ),

        "dietary_compliance": deepcopy(
            COMPLIANCE_PREDICTION
        ),

        "health_trend": deepcopy(
            HEALTH_PREDICTION
        ),
    }


@pytest.fixture
def explanation(engine, combined_prediction):

    return engine.explain_all(
        combined_prediction,
        synthetic_data=True,
    )


# ==========================================================
# COMBINED EXPLANATION TESTS
# ==========================================================

def test_combined_explanation_type(explanation):

    assert isinstance(
        explanation,
        CombinedExplanation,
    )


def test_combined_project(explanation):

    assert explanation.project == "NutriCare AI"


def test_combined_status(explanation):

    assert explanation.status == "SUCCESS"


def test_combined_model_count(explanation):

    assert explanation.total_models == 3


def test_combined_feature_count(explanation):

    assert explanation.total_input_features == 50


def test_combined_feature_sum(explanation):

    total = (
        explanation.food_recommendation.input_feature_count
        + explanation.dietary_compliance.input_feature_count
        + explanation.health_trend.input_feature_count
    )

    assert total == 50


# ==========================================================
# NESTED MODEL VALIDATION
# ==========================================================

def test_nested_food_type(explanation):

    assert isinstance(
        explanation.food_recommendation,
        FoodExplanation,
    )


def test_nested_compliance_type(explanation):

    assert isinstance(
        explanation.dietary_compliance,
        ComplianceExplanation,
    )


def test_nested_health_type(explanation):

    assert isinstance(
        explanation.health_trend,
        HealthExplanation,
    )


def test_food_prediction_preserved(explanation):

    food = explanation.food_recommendation

    assert food.predicted_class == 0

    assert food.predicted_label == "not_ordered"

    assert food.input_feature_count == 28

    for item in food.class_scores:

        assert item.score == FOOD_PREDICTION[
            "class_probabilities"
        ][str(item.class_id)]


def test_compliance_prediction_preserved(explanation):

    compliance = explanation.dietary_compliance

    assert compliance.predicted_compliance == (
        COMPLIANCE_PREDICTION["prediction"]
    )

    assert compliance.compliance_percentage == 73.51

    assert compliance.input_feature_count == 8


def test_health_prediction_preserved(explanation):

    health = explanation.health_trend

    assert health.predicted_class == 2

    assert health.predicted_label == "stable"

    assert health.input_feature_count == 14

    for item in health.class_scores:

        assert item.score == HEALTH_PREDICTION[
            "class_probabilities"
        ][str(item.class_id)]


# ==========================================================
# INDIVIDUAL VS COMBINED CONSISTENCY
# ==========================================================

def test_food_explanation_consistency(
    engine,
    explanation,
):

    individual = engine.explain_food(
        FOOD_PREDICTION,
        synthetic_data=True,
    )

    assert explanation.food_recommendation == individual


def test_compliance_explanation_consistency(
    engine,
    explanation,
):

    individual = engine.explain_compliance(
        COMPLIANCE_PREDICTION,
        synthetic_data=True,
    )

    assert explanation.dietary_compliance == individual


def test_health_explanation_consistency(
    engine,
    explanation,
):

    individual = engine.explain_health(
        HEALTH_PREDICTION,
        synthetic_data=True,
    )

    assert explanation.health_trend == individual


# ==========================================================
# SUMMARY VALIDATION
# ==========================================================

def test_combined_summary(explanation):

    summary = explanation.summary.lower()

    assert "not ordered" in summary

    assert "73.51%" in summary

    assert "stable" in summary

    assert "next-week" in summary

    assert "next-quarter" in summary


def test_combined_summary_research_warning(explanation):

    assert (
        "must not be interpreted as a combined "
        "clinical assessment"
        in explanation.summary
    )


# ==========================================================
# RESEARCH SAFETY VALIDATION
# ==========================================================

def test_combined_research_mode(explanation):

    assert explanation.mode == "RESEARCH_ONLY"

    assert explanation.audience == (
        "developer_research_only"
    )


def test_combined_safety_flags(explanation):

    assert explanation.clinical_use_allowed is False

    assert explanation.patient_consumption_allowed is False

    assert explanation.feature_attribution_available is False


@pytest.mark.parametrize(
    "model_name",
    [
        "food_recommendation",
        "dietary_compliance",
        "health_trend",
    ],
)
def test_nested_safety_flags(
    explanation,
    model_name,
):

    nested = getattr(
        explanation,
        model_name,
    )

    assert nested.mode == "RESEARCH_ONLY"

    assert nested.audience == "developer_research_only"

    assert nested.clinical_use_allowed is False

    assert nested.patient_consumption_allowed is False

    assert nested.feature_attribution_available is False

    assert nested.disclaimer

    assert nested.warnings

    assert nested.limitations


def test_combined_limitations(explanation):

    limitations = " ".join(
        explanation.limitations
    ).lower()

    assert "eight upstream feature formulas" in limitations

    assert "target leakage" in limitations

    assert "clinical validation" in limitations

    assert "holdout" in limitations


def test_combined_warnings(explanation):

    warnings = " ".join(
        explanation.warnings
    ).lower()

    assert "patient-facing" in warnings

    assert "clinical risk score" in warnings

    assert "patient meal plans" in warnings


def test_combined_disclaimer(explanation):

    assert "not medical advice" in explanation.disclaimer

    assert "synthetic research" in explanation.disclaimer


def test_food_specific_safety(explanation):

    food = explanation.food_recommendation

    assert food.probability_calibrated is False

    assert food.nutritional_suitability_verified is False


def test_health_specific_safety(explanation):

    health = explanation.health_trend

    assert health.probability_calibrated is False

    assert health.full_leakage_clearance is False


# ==========================================================
# DETERMINISTIC OUTPUT VALIDATION
# ==========================================================

def test_combined_deterministic_output(
    engine,
    combined_prediction,
):

    first = engine.explain_all(
        combined_prediction,
        synthetic_data=True,
    )

    second = engine.explain_all(
        combined_prediction,
        synthetic_data=True,
    )

    assert first == second

    assert (
        first.model_dump_json()
        == second.model_dump_json()
    )


# ==========================================================
# INPUT INTEGRITY
# ==========================================================

def test_combined_input_unchanged(
    engine,
    combined_prediction,
):

    original = deepcopy(
        combined_prediction
    )

    engine.explain_all(
        combined_prediction,
        synthetic_data=True,
    )

    assert combined_prediction == original


# ==========================================================
# JSON SERIALIZATION
# ==========================================================

def test_combined_json_serialization(explanation):

    serialized = explanation.model_dump_json()

    parsed = json.loads(serialized)

    assert parsed["project"] == "NutriCare AI"

    assert parsed["total_models"] == 3

    assert parsed["total_input_features"] == 50

    assert parsed["clinical_use_allowed"] is False

    assert parsed["patient_consumption_allowed"] is False

    assert "food_recommendation" in parsed

    assert "dietary_compliance" in parsed

    assert "health_trend" in parsed


def test_combined_json_round_trip(explanation):

    serialized = explanation.model_dump_json()

    restored = CombinedExplanation.model_validate_json(
        serialized
    )

    assert restored == explanation


# ==========================================================
# OFFLINE EXECUTION VALIDATION
# ==========================================================

def test_combined_explanation_without_network(
    engine,
    combined_prediction,
    monkeypatch,
):

    import socket

    def reject_network(*args, **kwargs):

        pytest.fail(
            "Network access is prohibited during explanation."
        )

    monkeypatch.setattr(
        socket.socket,
        "connect",
        reject_network,
    )

    monkeypatch.setattr(
        socket.socket,
        "connect_ex",
        reject_network,
    )

    monkeypatch.setattr(
        socket,
        "create_connection",
        reject_network,
    )

    result = engine.explain_all(
        combined_prediction,
        synthetic_data=True,
    )

    assert result.status == "SUCCESS"



# ==========================================================
# STEP 11.10.8 - SAFETY AND INVALID INPUT TESTING
# ==========================================================

from unittest.mock import Mock

from chatbot.ml_explanation_engine import (
    MLExplanationError,
)

from chatbot.ml_feature_metadata import (
    get_ml_metadata,
)

from chatbot.ml_prediction_schemas import (
    validate_prediction_response,
    validate_combined_response,
)


# ==========================================================
# RESEARCH PERMISSION TESTS
# ==========================================================

@pytest.mark.parametrize(
    "method_name",
    [
        "explain_food",
        "explain_compliance",
        "explain_health",
        "explain_model",
        "explain_all",
    ],
)
@pytest.mark.parametrize(
    "permissions",
    [
        {},
        {"synthetic_data": False},
        {"synthetic_data": 1},
        {"synthetic_data": "true"},
        {"synthetic_data": None},
        {
            "synthetic_data": True,
            "patient_facing": True,
        },
        {
            "synthetic_data": True,
            "patient_facing": 1,
        },
        {
            "synthetic_data": True,
            "patient_facing": None,
        },
    ],
)
def test_reject_unsafe_permissions(
    engine,
    combined_prediction,
    method_name,
    permissions,
):

    handler = getattr(engine, method_name)

    predictions = {
        "explain_food": FOOD_PREDICTION,
        "explain_compliance": COMPLIANCE_PREDICTION,
        "explain_health": HEALTH_PREDICTION,
        "explain_all": combined_prediction,
    }

    with pytest.raises(MLExplanationError):

        if method_name == "explain_model":

            handler(
                "food_recommendation",
                FOOD_PREDICTION,
                **permissions,
            )

        else:

            handler(
                predictions[method_name],
                **permissions,
            )


# ==========================================================
# UNSUPPORTED MODEL TESTS
# ==========================================================

@pytest.mark.parametrize(
    "model_name",
    [
        "unknown_model",
        "",
        "Food_Recommendation",
        None,
        123,
        [],
        {},
    ],
)
def test_reject_unsupported_model(
    engine,
    model_name,
):

    with pytest.raises(MLExplanationError):

        engine.explain_model(
            model_name,
            FOOD_PREDICTION,
            synthetic_data=True,
        )


# ==========================================================
# INVALID PREDICTION CONTAINER TESTS
# ==========================================================

@pytest.mark.parametrize(
    "prediction",
    [
        None,
        [],
        (),
        "",
        "invalid prediction",
        123,
        True,
        {},
    ],
)
def test_reject_invalid_prediction_container(
    engine,
    prediction,
):

    with pytest.raises(MLExplanationError):

        engine.explain_food(
            prediction,
            synthetic_data=True,
        )


# ==========================================================
# UNSAFE RESPONSE FIELD TESTS
# ==========================================================

@pytest.mark.parametrize(
    "model_name,method_name,fixture",
    [
        (
            "food_recommendation",
            "explain_food",
            FOOD_PREDICTION,
        ),
        (
            "dietary_compliance",
            "explain_compliance",
            COMPLIANCE_PREDICTION,
        ),
        (
            "health_trend",
            "explain_health",
            HEALTH_PREDICTION,
        ),
    ],
)
@pytest.mark.parametrize(
    "field,value",
    [
        ("clinical_use_allowed", True),
        ("clinical_use_allowed", 0),
        ("patient_consumption_allowed", True),
        ("patient_consumption_allowed", 0),
        ("mode", "CLINICAL"),
        ("status", "FAILED"),
        ("input_feature_count", 999),
        ("interpretation", ""),
        ("model", "unknown_model"),
    ],
)
def test_reject_unsafe_prediction_fields(
    engine,
    model_name,
    method_name,
    fixture,
    field,
    value,
):

    prediction = deepcopy(fixture)

    prediction[field] = value

    handler = getattr(engine, method_name)

    with pytest.raises(MLExplanationError):

        handler(
            prediction,
            synthetic_data=True,
        )


# ==========================================================
# INVALID FOOD PREDICTIONS
# ==========================================================

@pytest.mark.parametrize(
    "invalid_class",
    [
        -1,
        2,
        100,
        True,
        0.5,
        "0",
        None,
    ],
)
def test_reject_invalid_food_class(
    engine,
    invalid_class,
):

    prediction = deepcopy(FOOD_PREDICTION)

    prediction["prediction"] = invalid_class

    with pytest.raises(MLExplanationError):

        engine.explain_food(
            prediction,
            synthetic_data=True,
        )


# ==========================================================
# INVALID COMPLIANCE PREDICTIONS
# ==========================================================

@pytest.mark.parametrize(
    "invalid_score",
    [
        -0.01,
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "0.75",
        None,
    ],
)
def test_reject_invalid_compliance_score(
    engine,
    invalid_score,
):

    prediction = deepcopy(
        COMPLIANCE_PREDICTION
    )

    prediction["prediction"] = invalid_score

    with pytest.raises(MLExplanationError):

        engine.explain_compliance(
            prediction,
            synthetic_data=True,
        )


# ==========================================================
# INVALID HEALTH TREND PREDICTIONS
# ==========================================================

@pytest.mark.parametrize(
    "invalid_class",
    [
        -1,
        3,
        100,
        True,
        1.5,
        "2",
        None,
    ],
)
def test_reject_invalid_health_class(
    engine,
    invalid_class,
):

    prediction = deepcopy(HEALTH_PREDICTION)

    prediction["prediction"] = invalid_class

    with pytest.raises(MLExplanationError):

        engine.explain_health(
            prediction,
            synthetic_data=True,
        )


# ==========================================================
# INVALID CLASS PROBABILITIES
# ==========================================================

@pytest.mark.parametrize(
    "probabilities",
    [
        {},
        {"0": 1.0},
        {"0": 0.4, "1": 0.4},
        {"0": 0.8, "1": 0.8},
        {"0": -0.1, "1": 1.1},
        {"0": float("nan"), "1": 0.5},
        {"0": float("inf"), "1": 0.5},
        {"0": True, "1": 0.0},
        {"0": "0.5", "1": 0.5},
        {"0": 0.4, "1": 0.4, "2": 0.2},
        None,
        [],
    ],
)
def test_reject_invalid_class_probabilities(
    engine,
    probabilities,
):

    prediction = deepcopy(FOOD_PREDICTION)

    prediction["class_probabilities"] = probabilities

    with pytest.raises(MLExplanationError):

        engine.explain_food(
            prediction,
            synthetic_data=True,
        )


# ==========================================================
# MISSING REQUIRED RESPONSE FIELDS
# ==========================================================

@pytest.mark.parametrize(
    "field",
    [
        "status",
        "mode",
        "clinical_use_allowed",
        "patient_consumption_allowed",
        "interpretation",
        "model",
        "prediction",
        "input_feature_count",
        "class_probabilities",
    ],
)
def test_reject_missing_prediction_fields(
    engine,
    field,
):

    prediction = deepcopy(FOOD_PREDICTION)

    prediction.pop(field)

    with pytest.raises(MLExplanationError):

        engine.explain_food(
            prediction,
            synthetic_data=True,
        )


# ==========================================================
# UNEXPECTED RESPONSE FIELDS
# ==========================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("extra_field", "unexpected"),
        ("patient_name", "Synthetic Example"),
        ("medical_diagnosis", "unsupported"),
        ("clinical_recommendation", "unsupported"),
        ("confidence", 0.99),
    ],
)
def test_reject_unexpected_prediction_fields(
    engine,
    field,
    value,
):

    prediction = deepcopy(FOOD_PREDICTION)

    prediction[field] = value

    with pytest.raises(MLExplanationError):

        engine.explain_food(
            prediction,
            synthetic_data=True,
        )


# ==========================================================
# INVALID COMBINED RESPONSE TESTS
# ==========================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("clinical_use_allowed", True),
        ("patient_consumption_allowed", True),
        ("mode", "CLINICAL"),
        ("status", "FAILED"),
        ("project", "Unknown Project"),
        ("food_recommendation", None),
        ("dietary_compliance", {}),
        ("health_trend", []),
    ],
)
def test_reject_invalid_combined_response(
    engine,
    combined_prediction,
    field,
    value,
):

    combined_prediction[field] = value

    with pytest.raises(MLExplanationError):

        engine.explain_all(
            combined_prediction,
            synthetic_data=True,
        )


@pytest.mark.parametrize(
    "model_name",
    [
        "food_recommendation",
        "dietary_compliance",
        "health_trend",
    ],
)
def test_reject_missing_combined_model(
    engine,
    combined_prediction,
    model_name,
):

    combined_prediction.pop(model_name)

    with pytest.raises(MLExplanationError):

        engine.explain_all(
            combined_prediction,
            synthetic_data=True,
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
    "field,value",
    [
        ("clinical_use_allowed", True),
        ("patient_consumption_allowed", True),
        ("mode", "CLINICAL"),
    ],
)
def test_reject_unsafe_nested_prediction(
    engine,
    combined_prediction,
    model_name,
    field,
    value,
):

    combined_prediction[model_name][field] = value

    with pytest.raises(MLExplanationError):

        engine.explain_all(
            combined_prediction,
            synthetic_data=True,
        )


# ==========================================================
# METADATA CONSISTENCY TESTS
# ==========================================================

def test_reject_incorrect_food_metadata():

    metadata = Mock(
        wraps=get_ml_metadata()
    )

    metadata.get_class_mapping.side_effect = (
        lambda model_name: (
            {0: "ordered", 1: "not_ordered"}
            if model_name == "food_recommendation"
            else {0: "declining", 1: "improving", 2: "stable"}
        )
    )

    with pytest.raises(
        MLExplanationError,
        match="Food metadata",
    ):

        MLExplanationEngine(metadata=metadata)


def test_reject_incorrect_health_metadata():

    metadata = Mock(
        wraps=get_ml_metadata()
    )

    metadata.get_class_mapping.side_effect = (
        lambda model_name: (
            {0: "not_ordered", 1: "ordered"}
            if model_name == "food_recommendation"
            else {0: "stable", 1: "improving", 2: "declining"}
        )
    )

    with pytest.raises(
        MLExplanationError,
        match="Health metadata",
    ):

        MLExplanationEngine(metadata=metadata)


def test_reject_incorrect_metadata_feature_count():

    metadata = Mock(
        wraps=get_ml_metadata()
    )

    metadata.get_feature_names.return_value = [
        "invalid_feature"
    ]

    with pytest.raises(
        MLExplanationError,
        match="Feature count mismatch",
    ):

        MLExplanationEngine(metadata=metadata)


@pytest.mark.parametrize(
    "mapping",
    [
        None,
        [],
        {"invalid": "invalid"},
        {0: 123},
        {0: "ordered", "0": "not_ordered"},
    ],
)
def test_reject_invalid_metadata_mapping(mapping):

    with pytest.raises(MLExplanationError):

        MLExplanationEngine.normalize_class_mapping(
            mapping
        )


# ==========================================================
# VALID BOUNDARY VALUES
# ==========================================================

@pytest.mark.parametrize(
    "score,expected_percentage",
    [
        (0.0, 0.0),
        (1.0, 100.0),
        (0.5, 50.0),
    ],
)
def test_valid_compliance_boundaries(
    engine,
    score,
    expected_percentage,
):

    prediction = deepcopy(
        COMPLIANCE_PREDICTION
    )

    prediction["prediction"] = score

    result = engine.explain_compliance(
        prediction,
        synthetic_data=True,
    )

    assert result.predicted_compliance == score

    assert (
        result.compliance_percentage
        == expected_percentage
    )


@pytest.mark.parametrize(
    "class_id,label",
    [
        (0, "not_ordered"),
        (1, "ordered"),
    ],
)
def test_all_valid_food_classes(
    engine,
    class_id,
    label,
):

    prediction = deepcopy(FOOD_PREDICTION)

    prediction["prediction"] = class_id

    prediction["class_probabilities"] = {
        "0": 0.8 if class_id == 0 else 0.2,
        "1": 0.8 if class_id == 1 else 0.2,
    }

    result = engine.explain_food(
        prediction,
        synthetic_data=True,
    )

    assert result.predicted_class == class_id

    assert result.predicted_label == label


@pytest.mark.parametrize(
    "class_id,label",
    [
        (0, "declining"),
        (1, "improving"),
        (2, "stable"),
    ],
)
def test_all_valid_health_classes(
    engine,
    class_id,
    label,
):

    prediction = deepcopy(HEALTH_PREDICTION)

    prediction["prediction"] = class_id

    prediction["class_probabilities"] = {
        str(index): (
            0.8 if index == class_id else 0.1
        )
        for index in range(3)
    }

    result = engine.explain_health(
        prediction,
        synthetic_data=True,
    )

    assert result.predicted_class == class_id

    assert result.predicted_label == label


# ==========================================================
# TYPED RESPONSE COMPATIBILITY
# ==========================================================

@pytest.mark.parametrize(
    "model_name,fixture",
    [
        ("food_recommendation", FOOD_PREDICTION),
        ("dietary_compliance", COMPLIANCE_PREDICTION),
        ("health_trend", HEALTH_PREDICTION),
    ],
)
def test_typed_prediction_compatibility(
    engine,
    model_name,
    fixture,
):

    typed_prediction = validate_prediction_response(
        model_name,
        deepcopy(fixture),
    )

    from_object = engine.explain_model(
        model_name,
        typed_prediction,
        synthetic_data=True,
    )

    from_dictionary = engine.explain_model(
        model_name,
        fixture,
        synthetic_data=True,
    )

    assert from_object == from_dictionary


def test_typed_combined_prediction_compatibility(
    engine,
    combined_prediction,
):

    typed_prediction = validate_combined_response(
        combined_prediction
    )

    from_object = engine.explain_all(
        typed_prediction,
        synthetic_data=True,
    )

    from_dictionary = engine.explain_all(
        combined_prediction,
        synthetic_data=True,
    )

    assert from_object == from_dictionary


# ==========================================================
# REVALIDATE MODIFIED TYPED RESPONSE
# ==========================================================

def test_reject_modified_typed_prediction(engine):

    prediction = validate_prediction_response(
        "food_recommendation",
        deepcopy(FOOD_PREDICTION),
    )

    unsafe_prediction = prediction.model_copy(
        update={
            "clinical_use_allowed": True,
        }
    )

    with pytest.raises(MLExplanationError):

        engine.explain_food(
            unsafe_prediction,
            synthetic_data=True,
        )


# ==========================================================
# VALIDATION FAILURE INPUT INTEGRITY
# ==========================================================

def test_invalid_prediction_remains_unchanged(engine):

    prediction = deepcopy(FOOD_PREDICTION)

    prediction["clinical_use_allowed"] = True

    original = deepcopy(prediction)

    with pytest.raises(MLExplanationError):

        engine.explain_food(
            prediction,
            synthetic_data=True,
        )

    assert prediction == original
