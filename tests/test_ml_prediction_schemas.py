
import copy

import pytest

from chatbot.ml_prediction_schemas import (
    FoodPredictionResponse,
    CompliancePredictionResponse,
    HealthPredictionResponse,
    CombinedPredictionResponse,
    MLPredictionSchemaError,
    validate_prediction_response,
    validate_combined_response
)


# ==========================================================
# NUTRICARE AI - ML PREDICTION SCHEMA TESTS
# STEP 11.9.5
# OFFLINE MOCK RESPONSES ONLY
# ==========================================================


# ==========================================================
# COMMON RESPONSE FIXTURE
# ==========================================================

@pytest.fixture
def common():

    return {
        "status": "SUCCESS",
        "mode": "RESEARCH_ONLY",
        "clinical_use_allowed": False,
        "patient_consumption_allowed": False
    }


# ==========================================================
# MODEL 1 - FOOD RESPONSE FIXTURE
# ==========================================================

@pytest.fixture
def food(common):

    return {
        **common,
        "model": "food_recommendation",
        "prediction": 1,
        "input_feature_count": 28,
        "class_probabilities": {
            "0": 0.30,
            "1": 0.70
        },
        "interpretation": (
            "Synthetic food ordering prediction. "
            "Not nutritional suitability."
        )
    }


# ==========================================================
# MODEL 2 - COMPLIANCE RESPONSE FIXTURE
# ==========================================================

@pytest.fixture
def compliance(common):

    return {
        **common,
        "model": "dietary_compliance",
        "prediction": 0.80,
        "input_feature_count": 8,
        "interpretation": (
            "Experimental dietary compliance estimate."
        )
    }


# ==========================================================
# MODEL 3 - HEALTH RESPONSE FIXTURE
# ==========================================================

@pytest.fixture
def health(common):

    return {
        **common,
        "model": "health_trend",
        "prediction": 2,
        "input_feature_count": 14,
        "class_probabilities": {
            "0": 0.15,
            "1": 0.10,
            "2": 0.75
        },
        "interpretation": (
            "Experimental health trend class. "
            "Not a medical diagnosis."
        )
    }


# ==========================================================
# COMBINED RESPONSE FIXTURE
# ==========================================================

@pytest.fixture
def combined(common, food, compliance, health):

    return {
        **common,
        "project": "NutriCare AI",
        "food_recommendation": food,
        "dietary_compliance": compliance,
        "health_trend": health
    }


# ==========================================================
# VALID INDIVIDUAL RESPONSES
# ==========================================================

def test_valid_food_response(food):

    result = validate_prediction_response(
        "food_recommendation",
        food
    )

    assert isinstance(
        result,
        FoodPredictionResponse
    )

    assert result.prediction == 1
    assert result.input_feature_count == 28

    assert result.class_probabilities == {
        "0": 0.30,
        "1": 0.70
    }


def test_valid_compliance_response(compliance):

    result = validate_prediction_response(
        "dietary_compliance",
        compliance
    )

    assert isinstance(
        result,
        CompliancePredictionResponse
    )

    assert result.prediction == 0.80
    assert result.input_feature_count == 8
    assert result.compliance_percentage == 80.0


def test_valid_health_response(health):

    result = validate_prediction_response(
        "health_trend",
        health
    )

    assert isinstance(
        result,
        HealthPredictionResponse
    )

    assert result.prediction == 2
    assert result.input_feature_count == 14


def test_valid_combined_response(combined):

    result = validate_combined_response(
        combined
    )

    assert isinstance(
        result,
        CombinedPredictionResponse
    )

    assert result.food_recommendation.prediction == 1
    assert result.dietary_compliance.prediction == 0.80
    assert result.health_trend.prediction == 2

    assert result.clinical_use_allowed is False
    assert result.patient_consumption_allowed is False


# ==========================================================
# FOOD CLASS VALIDATION
# ==========================================================

@pytest.mark.parametrize(
    "prediction",
    [0, 1]
)
def test_valid_food_classes(food, prediction):

    food["prediction"] = prediction

    result = validate_prediction_response(
        "food_recommendation",
        food
    )

    assert result.prediction == prediction


@pytest.mark.parametrize(
    "prediction",
    [-1, 2, 3, True, "1", 1.0, None]
)
def test_invalid_food_classes(food, prediction):

    food["prediction"] = prediction

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "food_recommendation",
            food
        )


# ==========================================================
# HEALTH CLASS VALIDATION
# ==========================================================

@pytest.mark.parametrize(
    "prediction",
    [0, 1, 2]
)
def test_valid_health_classes(health, prediction):

    health["prediction"] = prediction

    result = validate_prediction_response(
        "health_trend",
        health
    )

    assert result.prediction == prediction


@pytest.mark.parametrize(
    "prediction",
    [-1, 3, 4, True, "2", 2.0, None]
)
def test_invalid_health_classes(health, prediction):

    health["prediction"] = prediction

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "health_trend",
            health
        )


# ==========================================================
# COMPLIANCE RANGE VALIDATION
# ==========================================================

@pytest.mark.parametrize(
    "prediction,percentage",
    [
        (0.0, 0.0),
        (0.25, 25.0),
        (0.50, 50.0),
        (0.85, 85.0),
        (1.0, 100.0)
    ]
)
def test_valid_compliance_range(
    compliance,
    prediction,
    percentage
):

    compliance["prediction"] = prediction

    result = validate_prediction_response(
        "dietary_compliance",
        compliance
    )

    assert result.compliance_percentage == percentage


@pytest.mark.parametrize(
    "prediction",
    [
        -0.01,
        1.01,
        True,
        "0.8",
        None,
        float("nan"),
        float("inf"),
        float("-inf")
    ]
)
def test_invalid_compliance_range(
    compliance,
    prediction
):

    compliance["prediction"] = prediction

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "dietary_compliance",
            compliance
        )


# ==========================================================
# FOOD PROBABILITY VALIDATION
# ==========================================================

@pytest.mark.parametrize(
    "probabilities",
    [
        {"0": 0.5, "1": 0.5},
        {"0": 0.0, "1": 1.0},
        {"0": 1.0, "1": 0.0}
    ]
)
def test_valid_food_probabilities(
    food,
    probabilities
):

    food["class_probabilities"] = probabilities

    result = validate_prediction_response(
        "food_recommendation",
        food
    )

    assert result.class_probabilities == probabilities


@pytest.mark.parametrize(
    "probabilities",
    [
        {"0": 0.9, "1": 0.9},
        {"0": 0.2, "1": 0.2},
        {"0": -0.1, "1": 1.1},
        {"0": 1.1, "1": -0.1},
        {"0": 1.0},
        {"1": 1.0},
        {"0": 0.4, "2": 0.6},
        {"0": 0.3, "1": 0.7, "2": 0.0},
        {"0": float("nan"), "1": 0.5},
        {"0": float("inf"), "1": 0.5},
        {"0": "0.3", "1": "0.7"},
        {"0": True, "1": False},
        {},
        None
    ]
)
def test_invalid_food_probabilities(
    food,
    probabilities
):

    food["class_probabilities"] = probabilities

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "food_recommendation",
            food
        )


# ==========================================================
# HEALTH PROBABILITY VALIDATION
# ==========================================================

@pytest.mark.parametrize(
    "probabilities",
    [
        {"0": 0.2, "1": 0.3, "2": 0.5},
        {"0": 1.0, "1": 0.0, "2": 0.0},
        {"0": 0.0, "1": 1.0, "2": 0.0},
        {"0": 0.0, "1": 0.0, "2": 1.0}
    ]
)
def test_valid_health_probabilities(
    health,
    probabilities
):

    health["class_probabilities"] = probabilities

    result = validate_prediction_response(
        "health_trend",
        health
    )

    assert result.class_probabilities == probabilities


@pytest.mark.parametrize(
    "probabilities",
    [
        {"0": 0.5, "1": 0.5},
        {"0": 0.5, "1": 0.5, "2": 0.5},
        {"0": 0.1, "1": 0.1, "2": 0.1},
        {"0": -0.1, "1": 0.5, "2": 0.6},
        {"0": 0.1, "1": 0.2, "3": 0.7},
        {"0": 0.1, "1": 0.2, "2": float("nan")},
        {"0": 0.1, "1": 0.2, "2": "0.7"},
        {}
    ]
)
def test_invalid_health_probabilities(
    health,
    probabilities
):

    health["class_probabilities"] = probabilities

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "health_trend",
            health
        )


# ==========================================================
# FEATURE COUNT VALIDATION
# ==========================================================

@pytest.mark.parametrize(
    "count",
    [0, 27, 29, "28", 28.0, True, None]
)
def test_invalid_food_feature_count(food, count):

    food["input_feature_count"] = count

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "food_recommendation",
            food
        )


@pytest.mark.parametrize(
    "count",
    [7, 9, "8", 8.0]
)
def test_invalid_compliance_feature_count(
    compliance,
    count
):

    compliance["input_feature_count"] = count

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "dietary_compliance",
            compliance
        )


@pytest.mark.parametrize(
    "count",
    [13, 15, "14", 14.0]
)
def test_invalid_health_feature_count(
    health,
    count
):

    health["input_feature_count"] = count

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "health_trend",
            health
        )


# ==========================================================
# SAFETY FLAG VALIDATION
# ==========================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("clinical_use_allowed", True),
        ("clinical_use_allowed", 0),
        ("clinical_use_allowed", "false"),
        ("patient_consumption_allowed", True),
        ("patient_consumption_allowed", 0),
        ("patient_consumption_allowed", "false"),
        ("mode", "CLINICAL"),
        ("status", "FAILED")
    ]
)
def test_unsafe_response_flags(
    food,
    field,
    value
):

    food[field] = value

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "food_recommendation",
            food
        )


# ==========================================================
# REQUIRED RESPONSE FIELDS
# ==========================================================

@pytest.mark.parametrize(
    "field",
    [
        "status",
        "model",
        "prediction",
        "input_feature_count",
        "mode",
        "clinical_use_allowed",
        "patient_consumption_allowed",
        "class_probabilities",
        "interpretation"
    ]
)
def test_missing_response_fields(food, field):

    del food[field]

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "food_recommendation",
            food
        )


def test_unexpected_response_field(food):

    food["unexpected_field"] = "invalid"

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "food_recommendation",
            food
        )


def test_regression_probability_rejected(compliance):

    compliance["class_probabilities"] = {
        "0": 0.2,
        "1": 0.8
    }

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "dietary_compliance",
            compliance
        )


def test_wrong_model_identity(food):

    food["model"] = "health_trend"

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "food_recommendation",
            food
        )


def test_unknown_model(food):

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "unknown_model",
            food
        )


@pytest.mark.parametrize(
    "response",
    [None, [], "invalid", 100]
)
def test_invalid_response_container(response):

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "food_recommendation",
            response
        )


def test_empty_interpretation(food):

    food["interpretation"] = ""

    with pytest.raises(MLPredictionSchemaError):

        validate_prediction_response(
            "food_recommendation",
            food
        )


# ==========================================================
# COMBINED RESPONSE VALIDATION
# ==========================================================

@pytest.mark.parametrize(
    "model",
    [
        "food_recommendation",
        "dietary_compliance",
        "health_trend"
    ]
)
def test_missing_combined_model(combined, model):

    del combined[model]

    with pytest.raises(MLPredictionSchemaError):

        validate_combined_response(
            combined
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("clinical_use_allowed", True),
        ("patient_consumption_allowed", True),
        ("mode", "CLINICAL"),
        ("status", "FAILED"),
        ("project", "Unknown Project")
    ]
)
def test_invalid_combined_flags(
    combined,
    field,
    value
):

    combined[field] = value

    with pytest.raises(MLPredictionSchemaError):

        validate_combined_response(
            combined
        )


def test_unsafe_nested_response(combined):

    combined["health_trend"][
        "clinical_use_allowed"
    ] = True

    with pytest.raises(MLPredictionSchemaError):

        validate_combined_response(
            combined
        )


def test_invalid_nested_prediction(combined):

    combined["dietary_compliance"][
        "prediction"
    ] = 1.5

    with pytest.raises(MLPredictionSchemaError):

        validate_combined_response(
            combined
        )


def test_combined_unexpected_field(combined):

    combined["unknown_model"] = {}

    with pytest.raises(MLPredictionSchemaError):

        validate_combined_response(
            combined
        )


@pytest.mark.parametrize(
    "response",
    [None, [], "invalid", 100]
)
def test_invalid_combined_container(response):

    with pytest.raises(MLPredictionSchemaError):

        validate_combined_response(
            response
        )


# ==========================================================
# RESPONSE INTEGRITY
# ==========================================================

def test_response_not_modified(food):

    original = copy.deepcopy(food)

    validate_prediction_response(
        "food_recommendation",
        food
    )

    assert food == original


def test_combined_response_not_modified(combined):

    original = copy.deepcopy(combined)

    validate_combined_response(
        combined
    )

    assert combined == original


def test_combined_total_feature_count(combined):

    result = validate_combined_response(
        combined
    )

    total = (
        result.food_recommendation.input_feature_count
        + result.dietary_compliance.input_feature_count
        + result.health_trend.input_feature_count
    )

    assert total == 50


def test_response_serialization(food):

    result = validate_prediction_response(
        "food_recommendation",
        food
    )

    assert result.model_dump() == food


def test_combined_serialization(combined):

    result = validate_combined_response(
        combined
    )

    assert result.model_dump() == combined
