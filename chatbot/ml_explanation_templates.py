
"""
NutriCare AI - ML Explanation Templates.

Deterministic research-only interpretation of model outputs.

No Gemini API calls.
No ML prediction API calls.
No patient-specific medical recommendations.
"""

import math

from types import MappingProxyType


# ==========================================================
# SAFETY CONSTANTS
# ==========================================================

RESEARCH_MODE = "RESEARCH_ONLY"

CLINICAL_USE_ALLOWED = False

PATIENT_CONSUMPTION_ALLOWED = False

FEATURE_ATTRIBUTION_AVAILABLE = False


class ExplanationTemplateError(ValueError):
    """Invalid explanation template input."""


# ==========================================================
# VERIFIED CLASS LABELS
# ==========================================================

FOOD_CLASS_LABELS = MappingProxyType({
    0: "not_ordered",
    1: "ordered",
})

HEALTH_CLASS_LABELS = MappingProxyType({
    0: "declining",
    1: "improving",
    2: "stable",
})


# ==========================================================
# MODEL TITLES
# ==========================================================

MODEL_TITLES = MappingProxyType({
    "food_recommendation": "Food Ordering Preference Explanation",
    "dietary_compliance": "Dietary Compliance Explanation",
    "health_trend": "Health Trend Explanation",
})

COMBINED_TITLE = "NutriCare AI Combined Research Explanation"


# ==========================================================
# COMMON LIMITATIONS
# ==========================================================

COMMON_LIMITATIONS = (
    "The prediction is restricted to synthetic research data.",
    "Clinical validation has not been completed.",
    "Independent holdout evaluation remains pending.",
    "Feature-level attribution is not available in this explanation.",
    "The output does not establish a causal relationship.",
)

COMMON_WARNINGS = (
    "For developer and research use only.",
    "Do not use this output for patient-facing decisions.",
    "Do not use this output to diagnose or treat a medical condition.",
    "Do not change medication or treatment based on this output.",
)


# ==========================================================
# FOOD MODEL TEMPLATES
# ==========================================================

FOOD_INTERPRETATION = (
    "The model estimates synthetic food ordering preference. "
    "It does not determine nutritional or medical suitability."
)

FOOD_LIMITATIONS = COMMON_LIMITATIONS + (
    "The model predicts ordering behavior rather than dietary suitability.",
    "Classification probabilities have not been calibrated.",
    "Food safety and allergen suitability are not established.",
)

FOOD_WARNINGS = COMMON_WARNINGS + (
    "An ordered prediction is not a recommendation to consume the food.",
    "A not_ordered prediction does not mean the food is unhealthy.",
    "Do not infer disease-specific food suitability from this prediction.",
)


# ==========================================================
# COMPLIANCE MODEL TEMPLATES
# ==========================================================

COMPLIANCE_INTERPRETATION = (
    "The model estimates next-week dietary compliance "
    "on a scale from zero to one. "
    "The percentage is a converted regression output, "
    "not a probability or confidence score."
)

COMPLIANCE_LIMITATIONS = COMMON_LIMITATIONS + (
    "The upstream health compliance rate formula remains unverified.",
    "The output is an experimental next-week estimate.",
    "The estimate is not an observed dietary compliance measurement.",
    "Prediction uncertainty is not provided by this response.",
)

COMPLIANCE_WARNINGS = COMMON_WARNINGS + (
    "Do not classify a patient as compliant or non-compliant "
    "using this estimate.",
    "Do not change a dietary treatment plan based on this score.",
)


# ==========================================================
# HEALTH TREND MODEL TEMPLATES
# ==========================================================

HEALTH_INTERPRETATION = (
    "The model predicts an experimental next-quarter health "
    "trend category for a synthetic research fixture. "
    "It is not a medical diagnosis or validated clinical forecast."
)

HEALTH_LIMITATIONS = COMMON_LIMITATIONS + (
    "Classification probabilities have not been calibrated.",
    "Full target leakage clearance remains pending.",
    "Current health_trend is included as an input feature.",
    "Upstream health feature formulas remain partially unverified.",
    "The training data has substantial class imbalance.",
)

HEALTH_WARNINGS = COMMON_WARNINGS + (
    "A stable prediction does not establish that a patient is healthy.",
    "An improving prediction does not establish medical recovery.",
    "A declining prediction does not establish disease progression.",
    "Do not use the predicted class to determine treatment urgency.",
)


# ==========================================================
# COMBINED MODEL TEMPLATES
# ==========================================================

COMBINED_LIMITATIONS = COMMON_LIMITATIONS + (
    "Eight upstream feature formulas remain unresolved.",
    "Full Health Trend target leakage clearance remains pending.",
    "Food ordering preference is not nutritional suitability.",
    "Classification probabilities have not been calibrated.",
    "Combining the models does not establish clinical validity.",
)

COMBINED_WARNINGS = COMMON_WARNINGS + (
    "Do not combine these outputs into a clinical risk score.",
    "Do not generate patient meal plans from these predictions.",
    "Do not interpret model agreement as medical confirmation.",
)


# ==========================================================
# INPUT VALIDATION
# ==========================================================

def validate_model_name(model_name: str) -> str:

    if not isinstance(model_name, str):
        raise ExplanationTemplateError(
            "Model name must be a string."
        )

    if model_name not in MODEL_TITLES:
        raise ExplanationTemplateError(
            "Unsupported explanation model."
        )

    return model_name


def validate_class_id(
    class_id: int,
    allowed_labels,
) -> int:

    if type(class_id) is not int:
        raise ExplanationTemplateError(
            "Class ID must be an integer."
        )

    if class_id not in allowed_labels:
        raise ExplanationTemplateError(
            "Unsupported prediction class."
        )

    return class_id


def validate_unit_score(value: float) -> float:

    if type(value) not in (int, float):
        raise ExplanationTemplateError(
            "Model score must be numeric."
        )

    if not 0 <= value <= 1:
        raise ExplanationTemplateError(
            "Model score must be between zero and one."
        )

    if not math.isfinite(value):
        raise ExplanationTemplateError(
            "Model score must be finite."
        )

    return float(value)


# ==========================================================
# PERCENTAGE CONVERSION
# ==========================================================

def to_percentage(value: float) -> float:

    validated = validate_unit_score(value)

    return round(validated * 100, 2)


def format_percentage(value: float) -> str:

    return f"{to_percentage(value):.2f}%"


# ==========================================================
# LABEL RETRIEVAL
# ==========================================================

def get_food_label(class_id: int) -> str:

    validated = validate_class_id(
        class_id,
        FOOD_CLASS_LABELS,
    )

    return FOOD_CLASS_LABELS[validated]


def get_health_label(class_id: int) -> str:

    validated = validate_class_id(
        class_id,
        HEALTH_CLASS_LABELS,
    )

    return HEALTH_CLASS_LABELS[validated]


# ==========================================================
# FOOD SUMMARY
# ==========================================================

def build_food_summary(
    predicted_class: int,
    predicted_class_score: float,
) -> str:

    label = get_food_label(predicted_class)

    score_text = format_percentage(
        predicted_class_score
    )

    display_label = label.replace("_", " ")

    return (
        f"The synthetic food ordering model predicted "
        f"class {predicted_class} ({display_label}), "
        f"with a model score of {score_text}. "
        f"This is an uncalibrated ordering preference score "
        f"and does not establish nutritional suitability."
    )


# ==========================================================
# COMPLIANCE SUMMARY
# ==========================================================

def build_compliance_summary(
    predicted_compliance: float,
) -> str:

    percentage = format_percentage(
        predicted_compliance
    )

    return (
        f"The experimental dietary compliance model "
        f"estimated next-week compliance at {percentage} "
        f"for the synthetic research fixture. "
        f"This is a regression estimate, not an observed "
        f"outcome, probability, or confidence score."
    )


# ==========================================================
# HEALTH SUMMARY
# ==========================================================

def build_health_summary(
    predicted_class: int,
    predicted_class_score: float,
) -> str:

    label = get_health_label(predicted_class)

    score_text = format_percentage(
        predicted_class_score
    )

    return (
        f"The experimental health trend model predicted "
        f"class {predicted_class} ({label}) for the next "
        f"quarter, with a model score of {score_text}. "
        f"The score is uncalibrated, and full target "
        f"leakage clearance remains pending. "
        f"This output is not a medical diagnosis."
    )


# ==========================================================
# COMBINED SUMMARY
# ==========================================================

def build_combined_summary(
    food_class: int,
    compliance_score: float,
    health_class: int,
) -> str:

    food_label = get_food_label(
        food_class
    ).replace("_", " ")

    compliance_percentage = format_percentage(
        compliance_score
    )

    health_label = get_health_label(
        health_class
    )

    return (
        "Combined synthetic research results: "
        f"food ordering preference is {food_label}; "
        f"estimated next-week dietary compliance is "
        f"{compliance_percentage}; "
        f"experimental next-quarter health trend is "
        f"{health_label}. "
        "These outputs represent three separate research "
        "tasks and must not be interpreted as a combined "
        "clinical assessment."
    )


# ==========================================================
# TEMPLATE REGISTRY
# ==========================================================

MODEL_INTERPRETATIONS = MappingProxyType({
    "food_recommendation": FOOD_INTERPRETATION,
    "dietary_compliance": COMPLIANCE_INTERPRETATION,
    "health_trend": HEALTH_INTERPRETATION,
})

MODEL_LIMITATIONS = MappingProxyType({
    "food_recommendation": FOOD_LIMITATIONS,
    "dietary_compliance": COMPLIANCE_LIMITATIONS,
    "health_trend": HEALTH_LIMITATIONS,
})

MODEL_WARNINGS = MappingProxyType({
    "food_recommendation": FOOD_WARNINGS,
    "dietary_compliance": COMPLIANCE_WARNINGS,
    "health_trend": HEALTH_WARNINGS,
})


# ==========================================================
# TEMPLATE ACCESS METHODS
# ==========================================================

def get_model_title(model_name: str) -> str:

    return MODEL_TITLES[
        validate_model_name(model_name)
    ]


def get_model_interpretation(model_name: str) -> str:

    return MODEL_INTERPRETATIONS[
        validate_model_name(model_name)
    ]


def get_model_limitations(
    model_name: str,
) -> tuple[str, ...]:

    return MODEL_LIMITATIONS[
        validate_model_name(model_name)
    ]


def get_model_warnings(
    model_name: str,
) -> tuple[str, ...]:

    return MODEL_WARNINGS[
        validate_model_name(model_name)
    ]


def get_template_summary() -> dict:

    return {
        "status": "READY",
        "mode": RESEARCH_MODE,
        "supported_models": tuple(MODEL_TITLES),
        "total_models": len(MODEL_TITLES),
        "food_classes": dict(FOOD_CLASS_LABELS),
        "health_classes": dict(HEALTH_CLASS_LABELS),
        "clinical_use_allowed": CLINICAL_USE_ALLOWED,
        "patient_consumption_allowed": (
            PATIENT_CONSUMPTION_ALLOWED
        ),
        "feature_attribution_available": (
            FEATURE_ATTRIBUTION_AVAILABLE
        ),
        "gemini_required": False,
        "prediction_api_required": False,
    }


# ==========================================================
# MODULE VERIFICATION
# ==========================================================

if __name__ == "__main__":

    print("=" * 65)
    print("NUTRICARE AI - ML EXPLANATION TEMPLATES")
    print("=" * 65)

    # Previously verified synthetic research outputs.

    food_class = 0
    food_score = 0.5498072100749286

    compliance_score = 0.7350614052806902

    health_class = 2
    health_score = 0.8288195133209229

    print("\nMODEL 1 - FOOD RECOMMENDATION")
    print("-" * 65)

    print(
        build_food_summary(
            food_class,
            food_score,
        )
    )

    print("\nMODEL 2 - DIETARY COMPLIANCE")
    print("-" * 65)

    print(
        build_compliance_summary(
            compliance_score
        )
    )

    print("\nMODEL 3 - HEALTH TREND")
    print("-" * 65)

    print(
        build_health_summary(
            health_class,
            health_score,
        )
    )

    print("\nCOMBINED EXPLANATION")
    print("-" * 65)

    print(
        build_combined_summary(
            food_class,
            compliance_score,
            health_class,
        )
    )

    # Verify known output mappings.

    assert get_food_label(0) == "not_ordered"
    assert get_food_label(1) == "ordered"

    assert get_health_label(0) == "declining"
    assert get_health_label(1) == "improving"
    assert get_health_label(2) == "stable"

    assert to_percentage(food_score) == 54.98
    assert to_percentage(compliance_score) == 73.51
    assert to_percentage(health_score) == 82.88

    for model_name in MODEL_TITLES:

        assert get_model_title(model_name)
        assert get_model_interpretation(model_name)
        assert get_model_limitations(model_name)
        assert get_model_warnings(model_name)

    # Verify invalid input rejection.

    invalid_inputs = (
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        True,
        "0.5",
        None,
    )

    rejected = 0

    for value in invalid_inputs:

        try:
            validate_unit_score(value)

        except ExplanationTemplateError:
            rejected += 1

    assert rejected == len(invalid_inputs)

    print("\n" + "=" * 65)
    print("TEMPLATE VERIFICATION")
    print("=" * 65)

    print("Food class mapping: PASS")
    print("Health class mapping: PASS")
    print("Percentage conversion: PASS")
    print("Template registry: PASS")

    print(
        f"Invalid score rejection: "
        f"{rejected}/{len(invalid_inputs)} PASS"
    )

    summary = get_template_summary()

    print("\nMode:", summary["mode"])
    print("Supported models:", summary["total_models"])

    print(
        "Clinical use allowed:",
        summary["clinical_use_allowed"],
    )

    print(
        "Patient consumption allowed:",
        summary["patient_consumption_allowed"],
    )

    print(
        "Feature attribution available:",
        summary["feature_attribution_available"],
    )

    print("Gemini API calls: 0")
    print("ML prediction API calls: 0")

    print("\nOverall verification: PASS")
    print("=" * 65)
