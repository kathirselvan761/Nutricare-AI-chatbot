
from types import MappingProxyType


# =====================================================
# NUTRICARE AI - VERIFIED ML FEATURE CONTRACT
# Backend version: 1.2.0
# Research prototype only
# =====================================================


FOOD_FEATURES = (
    "age",
    "calculated_bmi",
    "recorded_condition_count",
    "condition_status_unknown",
    "has_hypertension",
    "has_type2_diabetes",
    "has_high_cholesterol",
    "has_prediabetes",
    "has_anemia",
    "has_obesity",
    "has_lactose_intolerance",
    "has_pcos",
    "has_ibs",
    "has_thyroid",
    "has_gluten_intolerance",
    "hour_sin",
    "hour_cos",
    "gender",
    "activity_level",
    "fitness_goal",
    "dietary_restrictions",
    "allergies",
    "cuisine_preferences",
    "dish_name",
    "cuisine_type",
    "context_time_of_day",
    "context_day",
    "context_season"
)


COMPLIANCE_FEATURES = (
    "health_compliance_rate",
    "previous_week_compliance",
    "weekly_compliance_change",
    "compliance_rolling_3weeks",
    "compliance_rolling_4weeks",
    "compliance_std_4weeks",
    "month",
    "week_of_year"
)


HEALTH_FEATURES = (
    "current_bmi",
    "bmi_change",
    "condition_severity_change",
    "nutritional_gap_score",
    "compliance_rate",
    "compliance_improvement",
    "previous_quarter_bmi",
    "previous_quarter_compliance",
    "quarterly_bmi_difference",
    "quarterly_compliance_difference",
    "bmi_rolling_2quarters",
    "compliance_rolling_2quarters",
    "quarter",
    "health_trend"
)


FEATURE_CONTRACTS = MappingProxyType({
    "food_recommendation": FOOD_FEATURES,
    "dietary_compliance": COMPLIANCE_FEATURES,
    "health_trend": HEALTH_FEATURES
})


EXPECTED_ALGORITHMS = MappingProxyType({
    "food_recommendation": "LightGBM",
    "dietary_compliance": "LightGBM",
    "health_trend": "XGBoost"
})


EXPECTED_FEATURE_COUNTS = MappingProxyType({
    "food_recommendation": 28,
    "dietary_compliance": 8,
    "health_trend": 14
})


class FeatureContractError(ValueError):
    pass


def get_expected_features(model_name: str) -> tuple:

    if model_name not in FEATURE_CONTRACTS:
        raise FeatureContractError(
            "Unsupported ML model"
        )

    return FEATURE_CONTRACTS[model_name]


def validate_feature_contract(
    model_name: str,
    actual_features: list[str]
) -> bool:

    expected = get_expected_features(model_name)

    if not isinstance(actual_features, (list, tuple)):
        raise FeatureContractError(
            "Invalid feature collection"
        )

    if any(
        not isinstance(feature, str)
        or not feature.strip()
        for feature in actual_features
    ):
        raise FeatureContractError(
            "Invalid feature name"
        )

    if len(actual_features) != len(set(actual_features)):
        raise FeatureContractError(
            "Duplicate features detected"
        )

    missing = sorted(
        set(expected) - set(actual_features)
    )

    unexpected = sorted(
        set(actual_features) - set(expected)
    )

    if missing or unexpected:

        raise FeatureContractError(
            f"Feature contract mismatch. "
            f"Missing: {missing}. "
            f"Unexpected: {unexpected}"
        )

    if tuple(actual_features) != expected:

        raise FeatureContractError(
            "Feature order mismatch"
        )

    return True


def validate_algorithm(
    model_name: str,
    algorithm: str
) -> bool:

    get_expected_features(model_name)

    expected = EXPECTED_ALGORITHMS[model_name]

    if algorithm != expected:
        raise FeatureContractError(
            "Model algorithm mismatch"
        )

    return True


def verify_registry() -> bool:

    for model_name, features in FEATURE_CONTRACTS.items():

        expected_count = EXPECTED_FEATURE_COUNTS[
            model_name
        ]

        if len(features) != expected_count:

            raise FeatureContractError(
                f"{model_name}: Invalid feature count"
            )

        if len(set(features)) != expected_count:

            raise FeatureContractError(
                f"{model_name}: Duplicate features"
            )

    return True


# Verify the registry when imported.
verify_registry()
