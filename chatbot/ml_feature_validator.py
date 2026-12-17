
import math
from collections.abc import Mapping

from chatbot.ml_feature_metadata import get_ml_metadata


# ==========================================================
# NUTRICARE AI - ML FEATURE VALIDATOR
# STEP 11.8.7
# SYNTHETIC RESEARCH USE ONLY
# ==========================================================

CLINICAL_USE_ALLOWED = False
PATIENT_PREDICTIONS_ALLOWED = False


class MLFeatureValidationError(ValueError):
    """Raised when ML input features are invalid."""
    pass


# ==========================================================
# NULLABLE FEATURES
# ==========================================================

NULLABLE_FEATURES = frozenset({
    "recorded_condition_count",
    "previous_week_compliance",
    "weekly_compliance_change",
    "compliance_rolling_3weeks",
    "compliance_rolling_4weeks",
    "compliance_std_4weeks",
    "previous_quarter_bmi",
    "previous_quarter_compliance",
    "quarterly_bmi_difference",
    "quarterly_compliance_difference",
    "bmi_rolling_2quarters",
    "compliance_rolling_2quarters"
})


# ==========================================================
# INTEGER FEATURES
# ==========================================================

INTEGER_FEATURES = frozenset({
    "recorded_condition_count",
    "condition_status_unknown",
    "month",
    "week_of_year",
    "quarter"
})


# ==========================================================
# NUMERIC RANGE RULES
# ==========================================================

NUMERIC_RANGES = {
    "recorded_condition_count": (0, 11),
    "condition_status_unknown": (0, 1),

    "hour_sin": (-1, 1),
    "hour_cos": (-1, 1),

    "health_compliance_rate": (0, 1),
    "previous_week_compliance": (0, 1),
    "weekly_compliance_change": (-1, 1),

    "compliance_rolling_3weeks": (0, 1),
    "compliance_rolling_4weeks": (0, 1),

    "compliance_std_4weeks": (0, None),

    "compliance_rate": (0, 1),
    "compliance_improvement": (-1, 1),

    "previous_quarter_compliance": (0, 1),
    "quarterly_compliance_difference": (-1, 1),
    "compliance_rolling_2quarters": (0, 1),

    "month": (1, 12),
    "week_of_year": (1, 53),
    "quarter": (1, 4)
}


POSITIVE_FEATURES = frozenset({
    "age",
    "calculated_bmi",
    "current_bmi",
    "previous_quarter_bmi",
    "bmi_rolling_2quarters"
})


# ==========================================================
# FEATURE VALIDATOR
# ==========================================================

class MLFeatureValidator:

    def __init__(self, metadata=None):

        self.metadata = (
            metadata
            if metadata is not None
            else get_ml_metadata()
        )

    # ------------------------------------------------------
    # RESEARCH SAFETY
    # ------------------------------------------------------

    @staticmethod
    def validate_research_mode(synthetic_data):

        if synthetic_data is not True:

            raise MLFeatureValidationError(
                "Only explicitly marked synthetic research "
                "data is permitted."
            )

        return True

    # ------------------------------------------------------
    # NULL VALIDATION
    # ------------------------------------------------------

    @staticmethod
    def is_nullable(feature_name):

        return (
            feature_name in NULLABLE_FEATURES
            or feature_name.startswith("has_")
        )

    # ------------------------------------------------------
    # NUMERIC VALIDATION
    # ------------------------------------------------------

    def validate_numeric(self, feature_name, value):

        if value is None:

            if self.is_nullable(feature_name):
                return None

            raise MLFeatureValidationError(
                f"{feature_name}: null value is not allowed"
            )

        if isinstance(value, bool):

            raise MLFeatureValidationError(
                f"{feature_name}: boolean values are not allowed"
            )

        if not isinstance(value, (int, float)):

            raise MLFeatureValidationError(
                f"{feature_name}: expected numeric value"
            )

        try:
            finite = math.isfinite(value)

        except (OverflowError, TypeError):

            finite = False

        if not finite:

            raise MLFeatureValidationError(
                f"{feature_name}: NaN or infinity is not allowed"
            )

        # Binary condition indicators

        if feature_name.startswith("has_"):

            if value not in (0, 1):

                raise MLFeatureValidationError(
                    f"{feature_name}: expected 0 or 1"
                )

            return int(value)

        # Integer features

        if feature_name in INTEGER_FEATURES:

            if value != int(value):

                raise MLFeatureValidationError(
                    f"{feature_name}: expected integer value"
                )

            value = int(value)

        # Positive values

        if feature_name in POSITIVE_FEATURES:

            if value <= 0:

                raise MLFeatureValidationError(
                    f"{feature_name}: must be greater than zero"
                )

        # Range validation

        if feature_name in NUMERIC_RANGES:

            minimum, maximum = NUMERIC_RANGES[
                feature_name
            ]

            if minimum is not None and value < minimum:

                raise MLFeatureValidationError(
                    f"{feature_name}: minimum allowed "
                    f"value is {minimum}"
                )

            if maximum is not None and value > maximum:

                raise MLFeatureValidationError(
                    f"{feature_name}: maximum allowed "
                    f"value is {maximum}"
                )

        return value

    # ------------------------------------------------------
    # CATEGORICAL VALIDATION
    # ------------------------------------------------------

    def validate_categorical(
        self,
        model_name,
        feature_name,
        value
    ):

        if value is None:

            raise MLFeatureValidationError(
                f"{feature_name}: categorical null is not allowed"
            )

        if not isinstance(value, str):

            raise MLFeatureValidationError(
                f"{feature_name}: expected string value"
            )

        allowed_values = self.metadata.get_allowed_categories(
            model_name,
            feature_name
        )

        if value not in allowed_values:

            raise MLFeatureValidationError(
                f"{feature_name}: value is not present "
                "in the fitted categorical vocabulary"
            )

        # Preserve exact fitted representation.
        # Do not lowercase, strip or reorder categories.

        return value

    # ------------------------------------------------------
    # COMPLETE FEATURE VALIDATION
    # ------------------------------------------------------

    def validate_features(
        self,
        model_name,
        features,
        *,
        synthetic_data=False
    ):

        self.validate_research_mode(
            synthetic_data
        )

        if not isinstance(features, Mapping):

            raise MLFeatureValidationError(
                "Features must be a dictionary"
            )

        self.metadata.validate_model_name(
            model_name
        )

        expected_features = self.metadata.get_feature_names(
            model_name
        )

        categorical_features = set(
            self.metadata.get_categorical_features(
                model_name
            )
        )

        if any(
            not isinstance(key, str)
            for key in features
        ):

            raise MLFeatureValidationError(
                "Feature names must be strings"
            )

        expected_set = set(expected_features)
        supplied_set = set(features.keys())

        missing = expected_set - supplied_set
        unexpected = supplied_set - expected_set

        if missing or unexpected:

            errors = []

            if missing:
                errors.append(
                    f"Missing features: {sorted(missing)}"
                )

            if unexpected:
                errors.append(
                    f"Unexpected features: {sorted(unexpected)}"
                )

            raise MLFeatureValidationError(
                "; ".join(errors)
            )

        validated = {}

        # Restore exact trained feature order.

        for feature_name in expected_features:

            value = features[feature_name]

            if feature_name in categorical_features:

                validated[feature_name] = (
                    self.validate_categorical(
                        model_name,
                        feature_name,
                        value
                    )
                )

            else:

                validated[feature_name] = (
                    self.validate_numeric(
                        feature_name,
                        value
                    )
                )

        return validated

    # ------------------------------------------------------
    # INDIVIDUAL MODEL VALIDATORS
    # ------------------------------------------------------

    def validate_food_features(
        self,
        features,
        *,
        synthetic_data=False
    ):

        return self.validate_features(
            "food_recommendation",
            features,
            synthetic_data=synthetic_data
        )

    def validate_compliance_features(
        self,
        features,
        *,
        synthetic_data=False
    ):

        return self.validate_features(
            "dietary_compliance",
            features,
            synthetic_data=synthetic_data
        )

    def validate_health_features(
        self,
        features,
        *,
        synthetic_data=False
    ):

        return self.validate_features(
            "health_trend",
            features,
            synthetic_data=synthetic_data
        )

    # ------------------------------------------------------
    # COMBINED MODEL VALIDATION
    # ------------------------------------------------------

    def validate_all_features(
        self,
        food,
        compliance,
        health,
        *,
        synthetic_data=False
    ):

        self.validate_research_mode(
            synthetic_data
        )

        return {
            "synthetic_data": True,

            "food": self.validate_food_features(
                food,
                synthetic_data=True
            ),

            "compliance": self.validate_compliance_features(
                compliance,
                synthetic_data=True
            ),

            "health": self.validate_health_features(
                health,
                synthetic_data=True
            )
        }


# ==========================================================
# STANDALONE OFFLINE VERIFICATION
# ==========================================================

if __name__ == "__main__":

    print("=" * 65)
    print("NUTRICARE AI - ML FEATURE VALIDATOR")
    print("=" * 65)

    validator = MLFeatureValidator()

    checks = [
        ("age", 45),
        ("calculated_bmi", 28.37),
        ("has_type2_diabetes", 1),
        ("has_hypertension", 0),
        ("hour_sin", 0.5),
        ("hour_cos", 0.866),
        ("health_compliance_rate", 0.75),
        ("previous_week_compliance", None),
        ("weekly_compliance_change", -0.15),
        ("month", 12),
        ("week_of_year", 51),
        ("quarter", 4)
    ]

    print("\nVALID NUMERIC FEATURE CHECKS")

    for feature, value in checks:

        validator.validate_numeric(
            feature,
            value
        )

        print(f"{feature}: {value} - PASS")

    print("\nINVALID NUMERIC FEATURE CHECKS")

    invalid_checks = [
        ("age", -10),
        ("has_type2_diabetes", 2),
        ("health_compliance_rate", 1.5),
        ("hour_sin", 2),
        ("month", 13),
        ("quarter", 5),
        ("age", None),
        ("age", True),
        ("age", "45"),
        ("age", float("nan")),
        ("age", float("inf"))
    ]

    for feature, value in invalid_checks:

        try:

            validator.validate_numeric(
                feature,
                value
            )

        except MLFeatureValidationError:

            print(
                f"{feature}: {value} - CORRECTLY REJECTED"
            )

        else:

            raise AssertionError(
                f"Invalid value accepted: {feature}"
            )

    print("\nCATEGORICAL FEATURE CHECKS")

    for model_name in (
        "food_recommendation",
        "dietary_compliance",
        "health_trend"
    ):

        for feature in validator.metadata.get_categorical_features(
            model_name
        ):

            categories = (
                validator.metadata.get_allowed_categories(
                    model_name,
                    feature
                )
            )

            validator.validate_categorical(
                model_name,
                feature,
                categories[0]
            )

            print(f"{model_name}.{feature} - PASS")

    print("\nRESEARCH SAFETY CHECK")

    try:

        validator.validate_research_mode(False)

    except MLFeatureValidationError:

        print("Non-synthetic request - CORRECTLY REJECTED")

    else:

        raise AssertionError(
            "Non-synthetic request accepted"
        )

    print("\nClinical use allowed: NO")
    print("Patient predictions allowed: NO")
    print("API prediction calls performed: NO")

    print("\nOVERALL OFFLINE FEATURE VALIDATOR: PASS")
