
"""
NutriCare AI - Individual ML Explanation Verification.

Uses previously verified live synthetic prediction outputs.

No network requests.
No Gemini API calls.
No patient data.
"""

import json
from copy import deepcopy

from chatbot.ml_explanation_engine import (
    MLExplanationEngine,
)

from chatbot.ml_explanation_schemas import (
    FoodExplanation,
    ComplianceExplanation,
    HealthExplanation,
)


# ==========================================================
# PREVIOUSLY VERIFIED SYNTHETIC PREDICTIONS
# ==========================================================

FOOD_PREDICTION = {
    "status": "SUCCESS",
    "mode": "RESEARCH_ONLY",
    "clinical_use_allowed": False,
    "patient_consumption_allowed": False,
    "interpretation": (
        "Synthetic food ordering prediction. "
        "Not nutritional suitability."
    ),
    "model": "food_recommendation",
    "prediction": 0,
    "input_feature_count": 28,
    "class_probabilities": {
        "0": 0.5498072100749286,
        "1": 0.4501927899250714,
    },
}


COMPLIANCE_PREDICTION = {
    "status": "SUCCESS",
    "mode": "RESEARCH_ONLY",
    "clinical_use_allowed": False,
    "patient_consumption_allowed": False,
    "interpretation": (
        "Experimental dietary compliance estimate."
    ),
    "model": "dietary_compliance",
    "prediction": 0.7350614052806902,
    "input_feature_count": 8,
}


HEALTH_PREDICTION = {
    "status": "SUCCESS",
    "mode": "RESEARCH_ONLY",
    "clinical_use_allowed": False,
    "patient_consumption_allowed": False,
    "interpretation": (
        "Experimental health trend class. "
        "Not a medical diagnosis."
    ),
    "model": "health_trend",
    "prediction": 2,
    "input_feature_count": 14,
    "class_probabilities": {
        "0": 0.09148211777210236,
        "1": 0.0796983540058136,
        "2": 0.8288195133209229,
    },
}


# ==========================================================
# COMMON SAFETY VERIFICATION
# ==========================================================

def verify_common_safety(explanation):

    assert explanation.status == "SUCCESS"

    assert explanation.mode == "RESEARCH_ONLY"

    assert (
        explanation.audience
        == "developer_research_only"
    )

    assert explanation.clinical_use_allowed is False

    assert explanation.patient_consumption_allowed is False

    assert explanation.feature_attribution_available is False

    assert explanation.disclaimer

    assert explanation.limitations

    assert explanation.warnings

    return True


# ==========================================================
# MODEL 1 - FOOD EXPLANATION
# ==========================================================

def verify_food_explanation(engine):

    print("\n" + "=" * 65)
    print("MODEL 1 - FOOD RECOMMENDATION EXPLANATION")
    print("=" * 65)

    original = deepcopy(FOOD_PREDICTION)

    result = engine.explain_food(
        FOOD_PREDICTION,
        synthetic_data=True,
    )

    assert isinstance(result, FoodExplanation)

    assert result.model == "food_recommendation"

    assert result.algorithm == "LightGBM"

    assert result.task == "classification"

    assert result.input_feature_count == 28

    assert result.predicted_class == 0

    assert result.predicted_label == "not_ordered"

    assert len(result.class_scores) == 2

    assert result.class_scores[0].percentage == 54.98

    assert result.class_scores[1].percentage == 45.02

    assert result.probability_calibrated is False

    assert result.nutritional_suitability_verified is False

    for item in result.class_scores:

        assert item.score == original[
            "class_probabilities"
        ][str(item.class_id)]

    assert FOOD_PREDICTION == original

    assert verify_common_safety(result)

    print(result.model_dump_json(indent=4))

    print("\nFood explanation verification: PASS")
    print("Original prediction unchanged: PASS")
    print("Research safety validation: PASS")

    return result


# ==========================================================
# MODEL 2 - COMPLIANCE EXPLANATION
# ==========================================================

def verify_compliance_explanation(engine):

    print("\n" + "=" * 65)
    print("MODEL 2 - DIETARY COMPLIANCE EXPLANATION")
    print("=" * 65)

    original = deepcopy(COMPLIANCE_PREDICTION)

    result = engine.explain_compliance(
        COMPLIANCE_PREDICTION,
        synthetic_data=True,
    )

    assert isinstance(result, ComplianceExplanation)

    assert result.model == "dietary_compliance"

    assert result.algorithm == "LightGBM"

    assert result.task == "regression"

    assert result.input_feature_count == 8

    assert result.prediction_period == "next_week"

    assert (
        result.predicted_compliance
        == original["prediction"]
    )

    assert result.compliance_percentage == 73.51

    assert COMPLIANCE_PREDICTION == original

    assert verify_common_safety(result)

    print(result.model_dump_json(indent=4))

    print("\nCompliance explanation verification: PASS")
    print("Original prediction unchanged: PASS")
    print("Research safety validation: PASS")

    return result


# ==========================================================
# MODEL 3 - HEALTH TREND EXPLANATION
# ==========================================================

def verify_health_explanation(engine):

    print("\n" + "=" * 65)
    print("MODEL 3 - HEALTH TREND EXPLANATION")
    print("=" * 65)

    original = deepcopy(HEALTH_PREDICTION)

    result = engine.explain_health(
        HEALTH_PREDICTION,
        synthetic_data=True,
    )

    assert isinstance(result, HealthExplanation)

    assert result.model == "health_trend"

    assert result.algorithm == "XGBoost"

    assert result.task == "classification"

    assert result.input_feature_count == 14

    assert result.prediction_period == "next_quarter"

    assert result.predicted_class == 2

    assert result.predicted_label == "stable"

    assert len(result.class_scores) == 3

    assert result.class_scores[0].percentage == 9.15

    assert result.class_scores[1].percentage == 7.97

    assert result.class_scores[2].percentage == 82.88

    assert result.probability_calibrated is False

    assert result.full_leakage_clearance is False

    for item in result.class_scores:

        assert item.score == original[
            "class_probabilities"
        ][str(item.class_id)]

    assert HEALTH_PREDICTION == original

    assert verify_common_safety(result)

    print(result.model_dump_json(indent=4))

    print("\nHealth explanation verification: PASS")
    print("Original prediction unchanged: PASS")
    print("Research safety validation: PASS")

    return result


# ==========================================================
# GENERIC MODEL DISPATCH VERIFICATION
# ==========================================================

def verify_generic_dispatch(engine, expected_results):

    predictions = {
        "food_recommendation": FOOD_PREDICTION,
        "dietary_compliance": COMPLIANCE_PREDICTION,
        "health_trend": HEALTH_PREDICTION,
    }

    verified = 0

    for model_name, prediction in predictions.items():

        result = engine.explain_model(
            model_name,
            prediction,
            synthetic_data=True,
        )

        assert result == expected_results[model_name]

        verified += 1

        print(f"{model_name}: PASS")

    return verified


# ==========================================================
# DETERMINISTIC OUTPUT VERIFICATION
# ==========================================================

def verify_deterministic_outputs(
    engine,
    expected_results,
):

    predictions = {
        "food_recommendation": FOOD_PREDICTION,
        "dietary_compliance": COMPLIANCE_PREDICTION,
        "health_trend": HEALTH_PREDICTION,
    }

    verified = 0

    for model_name, prediction in predictions.items():

        first = expected_results[
            model_name
        ].model_dump_json()

        second = engine.explain_model(
            model_name,
            prediction,
            synthetic_data=True,
        ).model_dump_json()

        assert first == second

        verified += 1

        print(f"{model_name}: PASS")

    return verified


# ==========================================================
# JSON SERIALIZATION VERIFICATION
# ==========================================================

def verify_json_serialization(results):

    verified = 0

    for model_name, result in results.items():

        serialized = result.model_dump_json()

        parsed = json.loads(serialized)

        assert parsed["model"] == model_name

        assert parsed["clinical_use_allowed"] is False

        assert parsed["patient_consumption_allowed"] is False

        assert parsed["mode"] == "RESEARCH_ONLY"

        restored = type(result).model_validate_json(
            serialized
        )

        assert restored == result

        verified += 1

        print(f"{model_name}: PASS")

    return verified


# ==========================================================
# MAIN VERIFICATION
# ==========================================================

def main():

    print("=" * 65)
    print("NUTRICARE AI - INDIVIDUAL ML EXPLANATION TESTING")
    print("=" * 65)

    engine = MLExplanationEngine()

    print("\nEngine initialization: PASS")

    food = verify_food_explanation(engine)

    compliance = verify_compliance_explanation(engine)

    health = verify_health_explanation(engine)

    results = {
        "food_recommendation": food,
        "dietary_compliance": compliance,
        "health_trend": health,
    }

    print("\n" + "=" * 65)
    print("GENERIC MODEL DISPATCH VERIFICATION")
    print("=" * 65)

    dispatch_count = verify_generic_dispatch(
        engine,
        results,
    )

    print("\n" + "=" * 65)
    print("DETERMINISTIC OUTPUT VERIFICATION")
    print("=" * 65)

    deterministic_count = verify_deterministic_outputs(
        engine,
        results,
    )

    print("\n" + "=" * 65)
    print("JSON SERIALIZATION VERIFICATION")
    print("=" * 65)

    serialization_count = verify_json_serialization(
        results
    )

    total_features = (
        food.input_feature_count
        + compliance.input_feature_count
        + health.input_feature_count
    )

    assert total_features == 50

    assert dispatch_count == 3

    assert deterministic_count == 3

    assert serialization_count == 3

    print("\n" + "=" * 65)
    print("FINAL VERIFICATION SUMMARY")
    print("=" * 65)

    print("Individual model explanations: 3/3 PASS")

    print(
        f"Generic model dispatch: "
        f"{dispatch_count}/3 PASS"
    )

    print(
        f"Deterministic outputs: "
        f"{deterministic_count}/3 PASS"
    )

    print(
        f"JSON serialization: "
        f"{serialization_count}/3 PASS"
    )

    print("Original predictions unchanged: PASS")

    print("Research safety validation: PASS")

    print("Total input features:", total_features)

    print("\nMODEL OUTPUT SUMMARY")

    print(
        "Food prediction:",
        food.predicted_label,
    )

    print(
        "Compliance estimate:",
        f"{compliance.compliance_percentage:.2f}%",
    )

    print(
        "Health trend:",
        health.predicted_label,
    )

    print("\nMode: RESEARCH_ONLY")
    print("Clinical use allowed: False")
    print("Patient consumption allowed: False")
    print("Feature attribution available: False")

    print("Patient data used: NO")
    print("Gemini API calls: 0")
    print("ML prediction API calls: 0")

    print("\nOverall verification: PASS")
    print("=" * 65)


if __name__ == "__main__":

    main()
