
"""
NutriCare AI - ML Explanation Template Tests.

Deterministic offline research explanation validation.
No Gemini API calls.
No ML prediction API calls.
No patient data.
"""

import pytest

from chatbot.ml_explanation_templates import (
    ExplanationTemplateError,
    FOOD_CLASS_LABELS,
    HEALTH_CLASS_LABELS,
    RESEARCH_MODE,
    CLINICAL_USE_ALLOWED,
    PATIENT_CONSUMPTION_ALLOWED,
    FEATURE_ATTRIBUTION_AVAILABLE,
    validate_model_name,
    validate_unit_score,
    to_percentage,
    format_percentage,
    get_food_label,
    get_health_label,
    build_food_summary,
    build_compliance_summary,
    build_health_summary,
    build_combined_summary,
    get_model_title,
    get_model_interpretation,
    get_model_limitations,
    get_model_warnings,
    get_template_summary,
)


MODEL_NAMES = (
    "food_recommendation",
    "dietary_compliance",
    "health_trend",
)


# ==========================================================
# RESEARCH SAFETY CONFIGURATION
# ==========================================================

def test_research_mode():

    assert RESEARCH_MODE == "RESEARCH_ONLY"


def test_clinical_use_disabled():

    assert CLINICAL_USE_ALLOWED is False


def test_patient_consumption_disabled():

    assert PATIENT_CONSUMPTION_ALLOWED is False


def test_feature_attribution_disabled():

    assert FEATURE_ATTRIBUTION_AVAILABLE is False


# ==========================================================
# VERIFIED CLASS MAPPINGS
# ==========================================================

def test_food_class_mapping():

    assert dict(FOOD_CLASS_LABELS) == {
        0: "not_ordered",
        1: "ordered",
    }


def test_health_class_mapping():

    assert dict(HEALTH_CLASS_LABELS) == {
        0: "declining",
        1: "improving",
        2: "stable",
    }


@pytest.mark.parametrize(
    "class_id,label",
    [
        (0, "not_ordered"),
        (1, "ordered"),
    ],
)
def test_valid_food_labels(class_id, label):

    assert get_food_label(class_id) == label


@pytest.mark.parametrize(
    "class_id,label",
    [
        (0, "declining"),
        (1, "improving"),
        (2, "stable"),
    ],
)
def test_valid_health_labels(class_id, label):

    assert get_health_label(class_id) == label


# ==========================================================
# INVALID CLASS REJECTION
# ==========================================================

@pytest.mark.parametrize(
    "class_id",
    [-1, 2, 999, True, False, "0", 0.5, None],
)
def test_invalid_food_classes(class_id):

    with pytest.raises(ExplanationTemplateError):

        get_food_label(class_id)


@pytest.mark.parametrize(
    "class_id",
    [-1, 3, 999, True, False, "2", 1.5, None],
)
def test_invalid_health_classes(class_id):

    with pytest.raises(ExplanationTemplateError):

        get_health_label(class_id)


# ==========================================================
# VALID MODEL REGISTRY
# ==========================================================

@pytest.mark.parametrize(
    "model_name",
    MODEL_NAMES,
)
def test_valid_model_names(model_name):

    validate_model_name(model_name)


@pytest.mark.parametrize(
    "model_name",
    [
        "",
        "unknown",
        "Food_Recommendation",
        None,
        123,
        [],
        {},
    ],
)
def test_invalid_model_names(model_name):

    with pytest.raises(ExplanationTemplateError):

        validate_model_name(model_name)


# ==========================================================
# NUMERIC SCORE VALIDATION
# ==========================================================

@pytest.mark.parametrize(
    "score",
    [0, 1, 0.0, 1.0, 0.5, 0.7350614052806902],
)
def test_valid_unit_scores(score):

    result = validate_unit_score(score)

    assert isinstance(result, float)

    assert result == float(score)


@pytest.mark.parametrize(
    "score",
    [
        -0.01,
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "0.5",
        None,
        [],
        {},
    ],
)
def test_invalid_unit_scores(score):

    with pytest.raises(ExplanationTemplateError):

        validate_unit_score(score)


# ==========================================================
# PERCENTAGE CONVERSION
# ==========================================================

@pytest.mark.parametrize(
    "score,expected",
    [
        (0.0, 0.0),
        (1.0, 100.0),
        (0.5, 50.0),
        (0.5498072100749286, 54.98),
        (0.4501927899250714, 45.02),
        (0.7350614052806902, 73.51),
        (0.09148211777210236, 9.15),
        (0.0796983540058136, 7.97),
        (0.8288195133209229, 82.88),
    ],
)
def test_percentage_conversion(score, expected):

    assert to_percentage(score) == expected


@pytest.mark.parametrize(
    "score,expected",
    [
        (0.0, "0.00%"),
        (1.0, "100.00%"),
        (0.5, "50.00%"),
        (0.5498072100749286, "54.98%"),
        (0.7350614052806902, "73.51%"),
        (0.8288195133209229, "82.88%"),
    ],
)
def test_percentage_formatting(score, expected):

    assert format_percentage(score) == expected


@pytest.mark.parametrize(
    "score",
    [-1, 2, True, "0.5", None, float("nan")],
)
def test_invalid_percentage_conversion(score):

    with pytest.raises(ExplanationTemplateError):

        to_percentage(score)


# ==========================================================
# FOOD EXPLANATION SUMMARY
# ==========================================================

@pytest.mark.parametrize(
    "class_id,score,label,percentage",
    [
        (
            0,
            0.5498072100749286,
            "not ordered",
            "54.98%",
        ),
        (
            1,
            0.4501927899250714,
            "ordered",
            "45.02%",
        ),
    ],
)
def test_food_summary(
    class_id,
    score,
    label,
    percentage,
):

    summary = build_food_summary(
        class_id,
        score,
    ).lower()

    assert label in summary

    assert percentage in summary

    assert "synthetic" in summary

    assert "uncalibrated" in summary

    assert "nutritional suitability" in summary


# ==========================================================
# COMPLIANCE EXPLANATION SUMMARY
# ==========================================================

@pytest.mark.parametrize(
    "score,percentage",
    [
        (0.0, "0.00%"),
        (0.5, "50.00%"),
        (0.7350614052806902, "73.51%"),
        (1.0, "100.00%"),
    ],
)
def test_compliance_summary(score, percentage):

    summary = build_compliance_summary(
        score
    ).lower()

    assert percentage in summary

    assert "next-week" in summary

    assert "experimental" in summary

    assert "regression estimate" in summary

    assert "not an observed outcome" in summary


# ==========================================================
# HEALTH TREND EXPLANATION SUMMARY
# ==========================================================

@pytest.mark.parametrize(
    "class_id,score,label,percentage",
    [
        (0, 0.8, "declining", "80.00%"),
        (1, 0.8, "improving", "80.00%"),
        (
            2,
            0.8288195133209229,
            "stable",
            "82.88%",
        ),
    ],
)
def test_health_summary(
    class_id,
    score,
    label,
    percentage,
):

    summary = build_health_summary(
        class_id,
        score,
    ).lower()

    assert label in summary

    assert percentage in summary

    assert "next quarter" in summary

    assert "uncalibrated" in summary

    assert "leakage" in summary

    assert "not a medical diagnosis" in summary


# ==========================================================
# COMBINED EXPLANATION SUMMARY
# ==========================================================

def test_combined_summary():

    summary = build_combined_summary(
        0,
        0.7350614052806902,
        2,
    ).lower()

    assert "not ordered" in summary

    assert "73.51%" in summary

    assert "stable" in summary

    assert "synthetic research" in summary

    assert "three separate research tasks" in summary

    assert "combined clinical assessment" in summary


# ==========================================================
# INVALID SUMMARY INPUTS
# ==========================================================

@pytest.mark.parametrize(
    "class_id,score",
    [
        (2, 0.5),
        (True, 0.5),
        (0, -0.1),
        (1, 1.1),
        (0, float("nan")),
    ],
)
def test_reject_invalid_food_summary(
    class_id,
    score,
):

    with pytest.raises(ExplanationTemplateError):

        build_food_summary(
            class_id,
            score,
        )


@pytest.mark.parametrize(
    "score",
    [-1, 2, True, None, float("inf")],
)
def test_reject_invalid_compliance_summary(score):

    with pytest.raises(ExplanationTemplateError):

        build_compliance_summary(score)


@pytest.mark.parametrize(
    "class_id,score",
    [
        (3, 0.5),
        (True, 0.5),
        (0, -0.1),
        (2, 1.1),
        (1, float("nan")),
    ],
)
def test_reject_invalid_health_summary(
    class_id,
    score,
):

    with pytest.raises(ExplanationTemplateError):

        build_health_summary(
            class_id,
            score,
        )


@pytest.mark.parametrize(
    "food,compliance,health",
    [
        (2, 0.5, 2),
        (0, -0.1, 2),
        (0, 0.5, 3),
        (True, 0.5, 2),
        (0, True, 2),
    ],
)
def test_reject_invalid_combined_summary(
    food,
    compliance,
    health,
):

    with pytest.raises(ExplanationTemplateError):

        build_combined_summary(
            food,
            compliance,
            health,
        )


# ==========================================================
# TEMPLATE REGISTRY
# ==========================================================

@pytest.mark.parametrize(
    "model_name",
    MODEL_NAMES,
)
def test_model_titles(model_name):

    title = get_model_title(model_name)

    assert isinstance(title, str)

    assert title.strip()


@pytest.mark.parametrize(
    "model_name",
    MODEL_NAMES,
)
def test_model_interpretations(model_name):

    interpretation = get_model_interpretation(
        model_name
    )

    assert isinstance(interpretation, str)

    assert interpretation.strip()


@pytest.mark.parametrize(
    "model_name",
    MODEL_NAMES,
)
def test_model_limitations(model_name):

    limitations = get_model_limitations(
        model_name
    )

    assert isinstance(limitations, tuple)

    assert len(limitations) > 0

    assert all(
        isinstance(item, str) and item.strip()
        for item in limitations
    )


@pytest.mark.parametrize(
    "model_name",
    MODEL_NAMES,
)
def test_model_warnings(model_name):

    warnings = get_model_warnings(
        model_name
    )

    assert isinstance(warnings, tuple)

    assert len(warnings) > 0

    assert all(
        isinstance(item, str) and item.strip()
        for item in warnings
    )


@pytest.mark.parametrize(
    "getter",
    [
        get_model_title,
        get_model_interpretation,
        get_model_limitations,
        get_model_warnings,
    ],
)
def test_registry_rejects_unknown_model(getter):

    with pytest.raises(ExplanationTemplateError):

        getter("unknown_model")


# ==========================================================
# IMMUTABLE CLASS MAPPINGS
# ==========================================================

def test_food_mapping_immutable():

    with pytest.raises(TypeError):

        FOOD_CLASS_LABELS[0] = "invalid"


def test_health_mapping_immutable():

    with pytest.raises(TypeError):

        HEALTH_CLASS_LABELS[2] = "invalid"


# ==========================================================
# TEMPLATE STATUS VERIFICATION
# ==========================================================

def test_template_summary():

    summary = get_template_summary()

    assert summary["status"] == "READY"

    assert summary["mode"] == "RESEARCH_ONLY"

    assert summary["total_models"] == 3

    assert summary["clinical_use_allowed"] is False

    assert summary["patient_consumption_allowed"] is False

    assert summary["feature_attribution_available"] is False

    assert summary["gemini_required"] is False

    assert summary["prediction_api_required"] is False


# ==========================================================
# DETERMINISTIC OUTPUT
# ==========================================================

def test_deterministic_food_summary():

    first = build_food_summary(0, 0.5498072100749286)

    second = build_food_summary(0, 0.5498072100749286)

    assert first == second


def test_deterministic_compliance_summary():

    first = build_compliance_summary(0.7350614052806902)

    second = build_compliance_summary(0.7350614052806902)

    assert first == second


def test_deterministic_health_summary():

    first = build_health_summary(2, 0.8288195133209229)

    second = build_health_summary(2, 0.8288195133209229)

    assert first == second


def test_deterministic_combined_summary():

    first = build_combined_summary(
        0, 0.7350614052806902, 2
    )

    second = build_combined_summary(
        0, 0.7350614052806902, 2
    )

    assert first == second


# ==========================================================
# OFFLINE EXECUTION
# ==========================================================

def test_templates_without_network(monkeypatch):

    import socket

    def reject_network(*args, **kwargs):

        pytest.fail(
            "Network access is prohibited."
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

    assert build_food_summary(0, 0.55)

    assert build_compliance_summary(0.73)

    assert build_health_summary(2, 0.82)

    assert build_combined_summary(0, 0.73, 2)
