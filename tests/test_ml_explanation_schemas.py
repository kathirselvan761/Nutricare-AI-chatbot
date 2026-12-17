
"""
NutriCare AI - Explanation Schema Tests.

Offline validation of structured research explanations.
"""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from chatbot.ml_explanation_engine import (
    MLExplanationEngine,
)

from chatbot.ml_explanation_schemas import (
    FoodExplanation,
    ComplianceExplanation,
    HealthExplanation,
    CombinedExplanation,
)

from test_ml_explanation import (
    FOOD_PREDICTION,
    COMPLIANCE_PREDICTION,
    HEALTH_PREDICTION,
)


# ==========================================================
# FIXTURES
# ==========================================================

@pytest.fixture(scope="module")
def engine():
    return MLExplanationEngine()


@pytest.fixture
def explanations(engine):

    return {
        "food": engine.explain_food(
            deepcopy(FOOD_PREDICTION),
            synthetic_data=True,
        ),
        "compliance": engine.explain_compliance(
            deepcopy(COMPLIANCE_PREDICTION),
            synthetic_data=True,
        ),
        "health": engine.explain_health(
            deepcopy(HEALTH_PREDICTION),
            synthetic_data=True,
        ),
    }


@pytest.fixture
def combined(engine):

    prediction = {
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

    return engine.explain_all(
        prediction,
        synthetic_data=True,
    )


# ==========================================================
# VALID SCHEMA TESTS
# ==========================================================

@pytest.mark.parametrize(
    "name,schema",
    [
        ("food", FoodExplanation),
        ("compliance", ComplianceExplanation),
        ("health", HealthExplanation),
    ],
)
def test_valid_explanation_schema(
    explanations,
    name,
    schema,
):

    result = explanations[name]

    restored = schema.model_validate(
        result.model_dump()
    )

    assert restored == result


def test_valid_combined_schema(combined):

    restored = CombinedExplanation.model_validate(
        combined.model_dump()
    )

    assert restored == combined


# ==========================================================
# RESEARCH SAFETY FLAGS
# ==========================================================

@pytest.mark.parametrize(
    "name",
    ["food", "compliance", "health"],
)
@pytest.mark.parametrize(
    "field,value",
    [
        ("clinical_use_allowed", True),
        ("patient_consumption_allowed", True),
        ("feature_attribution_available", True),
        ("mode", "CLINICAL"),
        ("audience", "patient"),
        ("status", "FAILED"),
    ],
)
def test_reject_unsafe_explanation_flags(
    explanations,
    name,
    field,
    value,
):

    result = explanations[name]

    data = result.model_dump()

    data[field] = value

    with pytest.raises(ValidationError):

        type(result).model_validate(data)


# ==========================================================
# FEATURE COUNT VALIDATION
# ==========================================================

@pytest.mark.parametrize(
    "name",
    ["food", "compliance", "health"],
)
@pytest.mark.parametrize(
    "count",
    [0, -1, 999, True, "28"],
)
def test_reject_invalid_feature_counts(
    explanations,
    name,
    count,
):

    result = explanations[name]

    data = result.model_dump()

    data["input_feature_count"] = count

    with pytest.raises(ValidationError):

        type(result).model_validate(data)


# ==========================================================
# CLASS LABEL VALIDATION
# ==========================================================

@pytest.mark.parametrize(
    "name",
    ["food", "health"],
)
@pytest.mark.parametrize(
    "label",
    ["unknown", "", "medical_diagnosis"],
)
def test_reject_invalid_class_labels(
    explanations,
    name,
    label,
):

    result = explanations[name]

    data = result.model_dump()

    data["predicted_label"] = label

    with pytest.raises(ValidationError):

        type(result).model_validate(data)


# ==========================================================
# INVALID PREDICTED CLASSES
# ==========================================================

@pytest.mark.parametrize(
    "name",
    ["food", "health"],
)
@pytest.mark.parametrize(
    "class_id",
    [-1, 999, True, "0", None],
)
def test_reject_invalid_predicted_classes(
    explanations,
    name,
    class_id,
):

    result = explanations[name]

    data = result.model_dump()

    data["predicted_class"] = class_id

    with pytest.raises(ValidationError):

        type(result).model_validate(data)


# ==========================================================
# COMPLIANCE RANGE VALIDATION
# ==========================================================

@pytest.mark.parametrize(
    "value",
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
def test_reject_invalid_compliance_values(
    explanations,
    value,
):

    data = explanations[
        "compliance"
    ].model_dump()

    data["predicted_compliance"] = value

    with pytest.raises(ValidationError):

        ComplianceExplanation.model_validate(
            data
        )


@pytest.mark.parametrize(
    "percentage",
    [-1.0, 101.0, float("nan"), float("inf")],
)
def test_reject_invalid_compliance_percentage(
    explanations,
    percentage,
):

    data = explanations[
        "compliance"
    ].model_dump()

    data["compliance_percentage"] = percentage

    with pytest.raises(ValidationError):

        ComplianceExplanation.model_validate(
            data
        )


def test_reject_inconsistent_compliance_percentage(
    explanations,
):

    data = explanations[
        "compliance"
    ].model_dump()

    data["compliance_percentage"] = 10.0

    with pytest.raises(ValidationError):

        ComplianceExplanation.model_validate(
            data
        )


# ==========================================================
# MODEL SPECIFIC SAFETY
# ==========================================================

@pytest.mark.parametrize(
    "name,field",
    [
        ("food", "probability_calibrated"),
        ("food", "nutritional_suitability_verified"),
        ("health", "probability_calibrated"),
        ("health", "full_leakage_clearance"),
    ],
)
def test_reject_unsupported_safety_claims(
    explanations,
    name,
    field,
):

    result = explanations[name]

    data = result.model_dump()

    data[field] = True

    with pytest.raises(ValidationError):

        type(result).model_validate(data)


# ==========================================================
# UNEXPECTED FIELDS
# ==========================================================

@pytest.mark.parametrize(
    "name",
    ["food", "compliance", "health"],
)
@pytest.mark.parametrize(
    "field",
    [
        "patient_name",
        "medical_diagnosis",
        "clinical_recommendation",
        "confidence",
    ],
)
def test_reject_unexpected_fields(
    explanations,
    name,
    field,
):

    result = explanations[name]

    data = result.model_dump()

    data[field] = "unsupported"

    with pytest.raises(ValidationError):

        type(result).model_validate(data)


# ==========================================================
# COMBINED SCHEMA SAFETY
# ==========================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("clinical_use_allowed", True),
        ("patient_consumption_allowed", True),
        ("feature_attribution_available", True),
        ("mode", "CLINICAL"),
        ("audience", "patient"),
        ("status", "FAILED"),
        ("total_models", 4),
        ("total_input_features", 999),
        ("project", "Unknown Project"),
    ],
)
def test_reject_invalid_combined_fields(
    combined,
    field,
    value,
):

    data = combined.model_dump()

    data[field] = value

    with pytest.raises(ValidationError):

        CombinedExplanation.model_validate(
            data
        )


@pytest.mark.parametrize(
    "model_name",
    [
        "food_recommendation",
        "dietary_compliance",
        "health_trend",
    ],
)
def test_reject_missing_nested_explanation(
    combined,
    model_name,
):

    data = combined.model_dump()

    data.pop(model_name)

    with pytest.raises(ValidationError):

        CombinedExplanation.model_validate(
            data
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
def test_reject_unsafe_nested_explanations(
    combined,
    model_name,
    field,
):

    data = combined.model_dump()

    data[model_name][field] = True

    with pytest.raises(ValidationError):

        CombinedExplanation.model_validate(
            data
        )


# ==========================================================
# JSON ROUND TRIP
# ==========================================================

@pytest.mark.parametrize(
    "name",
    ["food", "compliance", "health"],
)
def test_json_round_trip(
    explanations,
    name,
):

    result = explanations[name]

    restored = type(result).model_validate_json(
        result.model_dump_json()
    )

    assert restored == result


def test_combined_json_round_trip(combined):

    restored = CombinedExplanation.model_validate_json(
        combined.model_dump_json()
    )

    assert restored == combined
