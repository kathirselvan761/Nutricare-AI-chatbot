
import json
import math
from pathlib import Path

from chatbot.ml_feature_metadata import get_ml_metadata
from chatbot.ml_feature_builder import MLFeatureBuilder


# ==========================================================
# NUTRICARE AI - SYNTHETIC ML TEST FIXTURE GENERATOR
# STEP 11.8.9
# OFFLINE RESEARCH USE ONLY
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

OUTPUT_FILE = (
    BASE_DIR / "sample_data" / "sample_ml_features.json"
)

metadata = get_ml_metadata()

builder = MLFeatureBuilder(metadata=metadata)


# ==========================================================
# EXACT FITTED CATEGORY SELECTION
# ==========================================================

def select_category(
    model_name,
    feature_name,
    preferred_value=None
):

    categories = metadata.get_allowed_categories(
        model_name,
        feature_name
    )

    if not categories:
        raise ValueError(
            f"No fitted categories: {feature_name}"
        )

    if preferred_value in categories:
        return preferred_value

    # Fallback is for synthetic schema testing only.
    # It is not a clinical or dietary recommendation.

    selected = categories[0]

    print(
        f"{feature_name}: preferred category unavailable; "
        f"using fitted test category {selected!r}"
    )

    return selected


# ==========================================================
# MODEL 1 - FOOD RECOMMENDATION
# ==========================================================

def create_food_features():

    hour = 8

    features = {
        "age": 45,
        "calculated_bmi": 28.37,

        "recorded_condition_count": 2,
        "condition_status_unknown": 0,

        "has_hypertension": 1,
        "has_type2_diabetes": 1,
        "has_high_cholesterol": 0,
        "has_prediabetes": 0,
        "has_anemia": 0,
        "has_obesity": 0,
        "has_lactose_intolerance": 0,
        "has_pcos": 0,
        "has_ibs": 0,
        "has_thyroid": 0,
        "has_gluten_intolerance": 0,

        "hour_sin": math.sin(
            2 * math.pi * hour / 24
        ),

        "hour_cos": math.cos(
            2 * math.pi * hour / 24
        )
    }

    preferred_categories = {
        "gender": "male",
        "activity_level": "lightly_active",
        "fitness_goal": "manage_condition",
        "dietary_restrictions": "vegetarian",
        "allergies": "none",
        "cuisine_preferences": "south_indian",
        "dish_name": "idli",
        "cuisine_type": "south_indian",
        "context_time_of_day": "breakfast",
        "context_day": "wednesday",
        "context_season": "winter"
    }

    for feature_name, preferred_value in (
        preferred_categories.items()
    ):

        features[feature_name] = select_category(
            "food_recommendation",
            feature_name,
            preferred_value
        )

    return builder.build_food_features(
        features,
        synthetic_data=True
    )


# ==========================================================
# MODEL 2 - DIETARY COMPLIANCE
# ==========================================================

def create_compliance_features():

    # Explicit synthetic test values.
    # No historical patient records are used.

    features = {
        "health_compliance_rate": 0.80,

        "previous_week_compliance": None,

        "weekly_compliance_change": None,

        "compliance_rolling_3weeks": None,

        "compliance_rolling_4weeks": None,

        "compliance_std_4weeks": None,

        "month": 12,

        "week_of_year": 51
    }

    return builder.build_compliance_features(
        features,
        synthetic_data=True
    )


# ==========================================================
# MODEL 3 - HEALTH TREND
# ==========================================================

def create_health_features():

    # Explicit synthetic placeholders.
    # These are not clinically calculated health scores.

    features = {
        "current_bmi": 28.37,

        "bmi_change": -0.20,

        "condition_severity_change": 0.0,

        "nutritional_gap_score": 0.25,

        "compliance_rate": 0.80,

        "compliance_improvement": 0.05,

        "previous_quarter_bmi": None,

        "previous_quarter_compliance": None,

        "quarterly_bmi_difference": None,

        "quarterly_compliance_difference": None,

        "bmi_rolling_2quarters": None,

        "compliance_rolling_2quarters": None,

        "quarter": 4,

        "health_trend": select_category(
            "health_trend",
            "health_trend",
            "stable"
        )
    }

    return builder.build_health_features(
        features,
        synthetic_data=True
    )


# ==========================================================
# GENERATE COMBINED SYNTHETIC FIXTURE
# ==========================================================

def generate_fixture():

    food = create_food_features()

    compliance = create_compliance_features()

    health = create_health_features()

    payload = builder.build_all_features(
        food=food,
        compliance=compliance,
        health=health,
        synthetic_data=True
    )

    assert len(payload["food"]) == 28

    assert len(payload["compliance"]) == 8

    assert len(payload["health"]) == 14

    assert payload["synthetic_data"] is True

    return payload


# ==========================================================
# SAVE FIXTURE
# ==========================================================

def save_fixture(payload):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            payload,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False
        )

    return OUTPUT_FILE


# ==========================================================
# MAIN EXECUTION
# ==========================================================

if __name__ == "__main__":

    print("=" * 65)
    print("NUTRICARE AI - SYNTHETIC FIXTURE GENERATOR")
    print("=" * 65)

    payload = generate_fixture()

    path = save_fixture(payload)

    # Reload and validate the saved JSON file.

    verified = builder.load_sample_features(path)

    assert verified == payload

    print("\nMODEL 1 - FOOD RECOMMENDATION")
    print(
        "Features:",
        len(verified["food"])
    )
    print("Validation: PASS")

    print("\nMODEL 2 - DIETARY COMPLIANCE")
    print(
        "Features:",
        len(verified["compliance"])
    )
    print("Validation: PASS")

    print("\nMODEL 3 - HEALTH TREND")
    print(
        "Features:",
        len(verified["health"])
    )
    print("Validation: PASS")

    total_features = (
        len(verified["food"])
        + len(verified["compliance"])
        + len(verified["health"])
    )

    print("\nFINAL SUMMARY")

    print(
        json.dumps(
            {
                "status": "SUCCESS",
                "synthetic_data": True,
                "models_verified": 3,
                "total_features": total_features,
                "fixture_saved": True,
                "fixture_reload_verified": True,
                "unresolved_upstream_features": len(
                    builder.get_unresolved_features()
                ),
                "real_patient_data_used": False,
                "clinical_use_allowed": False,
                "patient_predictions_allowed": False,
                "prediction_calls_performed": False
            },
            indent=4
        )
    )

    print("\nSaved file:", path)

    print("\nOVERALL SYNTHETIC FIXTURE: PASS")
