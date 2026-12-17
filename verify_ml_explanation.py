
"""
NutriCare AI - Final ML Explanation Engine Verification.

Verifies the complete offline explanation pipeline using
previously verified synthetic research predictions.

No patient data.
No Gemini API calls.
No live ML prediction requests.
"""

import json
import socket

from copy import deepcopy
from unittest.mock import patch

from chatbot.ml_explanation_engine import (
    MLExplanationEngine,
    MLExplanationError,
)

from chatbot.ml_explanation_schemas import (
    CombinedExplanation,
)

from chatbot.ml_prediction_schemas import (
    validate_combined_response,
)

from chatbot.ml_explanation_templates import (
    get_template_summary,
)

from test_ml_explanation import (
    FOOD_PREDICTION,
    COMPLIANCE_PREDICTION,
    HEALTH_PREDICTION,
)


# ==========================================================
# CONFIGURATION
# ==========================================================

VERIFICATION_RESULTS = {}


# ==========================================================
# VERIFICATION HELPER
# ==========================================================

def verify(name, condition):

    if not condition:

        VERIFICATION_RESULTS[name] = "FAIL"

        raise AssertionError(
            f"Verification failed: {name}"
        )

    VERIFICATION_RESULTS[name] = "PASS"

    print(f"{name}: PASS")


# ==========================================================
# SYNTHETIC RESEARCH FIXTURE
# ==========================================================

def build_combined_fixture():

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


# ==========================================================
# NETWORK BLOCKER
# ==========================================================

def reject_network(*args, **kwargs):

    raise RuntimeError(
        "Network access is prohibited during "
        "final offline verification."
    )


# ==========================================================
# SAFETY REJECTION HELPER
# ==========================================================

def verify_rejection(name, operation):

    try:

        operation()

    except MLExplanationError:

        verify(name, True)

    else:

        verify(name, False)


# ==========================================================
# MAIN VERIFICATION
# ==========================================================

def main():

    print("=" * 70)
    print("NUTRICARE AI - FINAL ML EXPLANATION VERIFICATION")
    print("=" * 70)

    # ======================================================
    # PHASE 1 - ENGINE AND METADATA
    # ======================================================

    print("\nPHASE 1 - ENGINE AND METADATA")
    print("-" * 70)

    engine = MLExplanationEngine()

    engine_summary = engine.get_summary()

    template_summary = get_template_summary()

    verify(
        "Engine initialization",
        engine_summary["status"]
        == "READY_FOR_OFFLINE_TESTING",
    )

    verify(
        "Metadata consistency",
        engine_summary[
            "metadata_consistency_verified"
        ] is True,
    )

    verify(
        "Supported model count",
        engine_summary["total_models"] == 3,
    )

    verify(
        "Total input features",
        engine_summary["total_input_features"] == 50,
    )

    verify(
        "Template registry",
        template_summary["status"] == "READY",
    )

    # ======================================================
    # PHASE 2 - INDIVIDUAL EXPLANATIONS
    # ======================================================

    print("\nPHASE 2 - INDIVIDUAL EXPLANATIONS")
    print("-" * 70)

    food = engine.explain_food(
        deepcopy(FOOD_PREDICTION),
        synthetic_data=True,
    )

    compliance = engine.explain_compliance(
        deepcopy(COMPLIANCE_PREDICTION),
        synthetic_data=True,
    )

    health = engine.explain_health(
        deepcopy(HEALTH_PREDICTION),
        synthetic_data=True,
    )

    verify(
        "Food prediction label",
        food.predicted_class == 0
        and food.predicted_label == "not_ordered",
    )

    verify(
        "Food class scores",
        food.class_scores[0].percentage == 54.98
        and food.class_scores[1].percentage == 45.02,
    )

    verify(
        "Food feature count",
        food.input_feature_count == 28,
    )

    verify(
        "Compliance prediction preservation",
        compliance.predicted_compliance
        == COMPLIANCE_PREDICTION["prediction"],
    )

    verify(
        "Compliance percentage",
        compliance.compliance_percentage == 73.51,
    )

    verify(
        "Compliance feature count",
        compliance.input_feature_count == 8,
    )

    verify(
        "Health prediction label",
        health.predicted_class == 2
        and health.predicted_label == "stable",
    )

    verify(
        "Health class scores",
        health.class_scores[0].percentage == 9.15
        and health.class_scores[1].percentage == 7.97
        and health.class_scores[2].percentage == 82.88,
    )

    verify(
        "Health feature count",
        health.input_feature_count == 14,
    )

    # ======================================================
    # PHASE 3 - COMBINED EXPLANATION
    # ======================================================

    print("\nPHASE 3 - COMBINED EXPLANATION")
    print("-" * 70)

    fixture = build_combined_fixture()

    original_fixture = deepcopy(fixture)

    combined = engine.explain_all(
        fixture,
        synthetic_data=True,
    )

    verify(
        "Combined explanation type",
        isinstance(combined, CombinedExplanation),
    )

    verify(
        "Combined model count",
        combined.total_models == 3,
    )

    verify(
        "Combined feature count",
        combined.total_input_features == 50,
    )

    verify(
        "Food explanation consistency",
        combined.food_recommendation == food,
    )

    verify(
        "Compliance explanation consistency",
        combined.dietary_compliance == compliance,
    )

    verify(
        "Health explanation consistency",
        combined.health_trend == health,
    )

    verify(
        "Original prediction unchanged",
        fixture == original_fixture,
    )

    # ======================================================
    # PHASE 4 - SERIALIZATION
    # ======================================================

    print("\nPHASE 4 - SERIALIZATION")
    print("-" * 70)

    serialized = combined.model_dump_json()

    parsed = json.loads(serialized)

    verify(
        "JSON serialization",
        isinstance(parsed, dict)
        and parsed["project"] == "NutriCare AI",
    )

    restored = CombinedExplanation.model_validate_json(
        serialized
    )

    verify(
        "JSON round-trip",
        restored == combined,
    )

    typed_prediction = validate_combined_response(
        deepcopy(fixture)
    )

    typed_explanation = engine.explain_all(
        typed_prediction,
        synthetic_data=True,
    )

    verify(
        "Typed prediction compatibility",
        typed_explanation == combined,
    )

    repeated = engine.explain_all(
        deepcopy(fixture),
        synthetic_data=True,
    )

    verify(
        "Deterministic output",
        repeated.model_dump_json() == serialized,
    )

    # ======================================================
    # PHASE 5 - RESEARCH SAFETY
    # ======================================================

    print("\nPHASE 5 - RESEARCH SAFETY")
    print("-" * 70)

    all_explanations = (
        food,
        compliance,
        health,
        combined,
    )

    verify(
        "Research-only mode",
        all(
            item.mode == "RESEARCH_ONLY"
            for item in all_explanations
        ),
    )

    verify(
        "Developer research audience",
        all(
            item.audience == "developer_research_only"
            for item in all_explanations
        ),
    )

    verify(
        "Clinical use disabled",
        all(
            item.clinical_use_allowed is False
            for item in all_explanations
        ),
    )

    verify(
        "Patient consumption disabled",
        all(
            item.patient_consumption_allowed is False
            for item in all_explanations
        ),
    )

    verify(
        "Feature attribution disabled",
        all(
            item.feature_attribution_available is False
            for item in all_explanations
        ),
    )

    verify(
        "Research disclaimers preserved",
        all(
            item.disclaimer
            for item in all_explanations
        ),
    )

    verify(
        "Research limitations preserved",
        all(
            item.limitations
            for item in all_explanations
        ),
    )

    verify(
        "Research warnings preserved",
        all(
            item.warnings
            for item in all_explanations
        ),
    )

    verify(
        "Nutritional suitability not claimed",
        food.nutritional_suitability_verified is False,
    )

    verify(
        "Probability calibration not claimed",
        food.probability_calibrated is False
        and health.probability_calibrated is False,
    )

    verify(
        "Full leakage clearance not claimed",
        health.full_leakage_clearance is False,
    )

    # ======================================================
    # PHASE 6 - UNSAFE INPUT REJECTION
    # ======================================================

    print("\nPHASE 6 - UNSAFE INPUT REJECTION")
    print("-" * 70)

    verify_rejection(
        "Missing synthetic confirmation rejected",
        lambda: engine.explain_all(fixture),
    )

    verify_rejection(
        "Patient-facing request rejected",
        lambda: engine.explain_all(
            fixture,
            synthetic_data=True,
            patient_facing=True,
        ),
    )

    unsafe_clinical = deepcopy(fixture)

    unsafe_clinical["clinical_use_allowed"] = True

    verify_rejection(
        "Clinical prediction rejected",
        lambda: engine.explain_all(
            unsafe_clinical,
            synthetic_data=True,
        ),
    )

    unsafe_nested = deepcopy(fixture)

    unsafe_nested["health_trend"][
        "patient_consumption_allowed"
    ] = True

    verify_rejection(
        "Unsafe nested prediction rejected",
        lambda: engine.explain_all(
            unsafe_nested,
            synthetic_data=True,
        ),
    )

    invalid_compliance = deepcopy(fixture)

    invalid_compliance["dietary_compliance"][
        "prediction"
    ] = 1.5

    verify_rejection(
        "Invalid compliance prediction rejected",
        lambda: engine.explain_all(
            invalid_compliance,
            synthetic_data=True,
        ),
    )

    # ======================================================
    # PHASE 7 - OFFLINE EXECUTION
    # ======================================================

    print("\nPHASE 7 - OFFLINE EXECUTION")
    print("-" * 70)

    with (
        patch.object(
            socket.socket,
            "connect",
            reject_network,
        ),
        patch.object(
            socket.socket,
            "connect_ex",
            reject_network,
        ),
        patch.object(
            socket,
            "create_connection",
            reject_network,
        ),
    ):

        offline_engine = MLExplanationEngine()

        offline_result = offline_engine.explain_all(
            deepcopy(fixture),
            synthetic_data=True,
        )

        verify(
            "Offline engine execution",
            offline_result == combined,
        )

    verify(
        "Gemini dependency not required",
        engine_summary["gemini_required"] is False,
    )

    verify(
        "Live prediction API not required",
        engine_summary[
            "prediction_api_required"
        ] is False,
    )

    # ======================================================
    # FINAL RESULTS
    # ======================================================

    passed = sum(
        result == "PASS"
        for result in VERIFICATION_RESULTS.values()
    )

    total = len(VERIFICATION_RESULTS)

    print("\n" + "=" * 70)
    print("FINAL EXPLANATION ENGINE SUMMARY")
    print("=" * 70)

    print(f"Verification checks: {passed}/{total} PASS")

    print("Supported models: 3/3")

    print("Input features: 50/50")

    print("\nSYNTHETIC RESEARCH OUTPUTS")

    print(
        "Food ordering prediction:",
        food.predicted_label,
    )

    print(
        "Dietary compliance estimate:",
        f"{compliance.compliance_percentage:.2f}%",
    )

    print(
        "Health trend prediction:",
        health.predicted_label,
    )

    print("\nSAFETY STATUS")

    print("Mode: RESEARCH_ONLY")
    print("Clinical use allowed: False")
    print("Patient consumption allowed: False")
    print("Feature attribution available: False")
    print("Full leakage clearance: False")
    print("Patient data used: NO")
    print("Live API requests required: NO")

    print("\nOverall verification: PASS")

    print(
        "Explanation engine status: "
        "READY_FOR_RESEARCH_INTEGRATION"
    )

    print("=" * 70)


if __name__ == "__main__":

    main()
