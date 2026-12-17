
import json
from pathlib import Path
from collections.abc import Mapping

from chatbot.ml_feature_metadata import get_ml_metadata

from chatbot.ml_feature_validator import (
    MLFeatureValidator,
    MLFeatureValidationError
)


# ==========================================================
# NUTRICARE AI - SYNTHETIC ML FEATURE BUILDER
# STEP 11.8.8
# OFFLINE RESEARCH USE ONLY
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

SAMPLE_FEATURE_FILE = (
    BASE_DIR / "sample_data" / "sample_ml_features.json"
)

CLINICAL_USE_ALLOWED = False
PATIENT_PREDICTIONS_ALLOWED = False

MODEL_NAMES = (
    "food_recommendation",
    "dietary_compliance",
    "health_trend"
)


class MLFeatureBuilderError(ValueError):
    """Raised when synthetic feature preparation fails."""
    pass


class MLFeatureBuilder:

    def __init__(self, metadata=None):

        self.metadata = (
            metadata
            if metadata is not None
            else get_ml_metadata()
        )

        self.validator = MLFeatureValidator(
            metadata=self.metadata
        )

    # ------------------------------------------------------
    # RESEARCH SAFETY
    # ------------------------------------------------------

    @staticmethod
    def verify_synthetic_data(synthetic_data):

        if synthetic_data is not True:

            raise MLFeatureBuilderError(
                "Only explicitly marked synthetic "
                "test data is permitted."
            )

        return True

    # ------------------------------------------------------
    # MODEL VALIDATION
    # ------------------------------------------------------

    @staticmethod
    def verify_model_name(model_name):

        if model_name not in MODEL_NAMES:

            raise MLFeatureBuilderError(
                f"Unsupported model: {model_name}"
            )

    # ------------------------------------------------------
    # LOAD SYNTHETIC FIXTURE
    # ------------------------------------------------------

    def load_sample_features(self, file_path=None):

        path = (
            Path(file_path)
            if file_path is not None
            else SAMPLE_FEATURE_FILE
        )

        if not path.is_file():

            raise MLFeatureBuilderError(
                f"Synthetic fixture not found: {path}"
            )

        try:

            with path.open(
                "r",
                encoding="utf-8-sig"
            ) as file:

                data = json.load(file)

        except (OSError, ValueError) as error:

            raise MLFeatureBuilderError(
                "Unable to load synthetic fixture"
            ) from error

        if not isinstance(data, dict):

            raise MLFeatureBuilderError(
                "Synthetic fixture must be a JSON object"
            )

        expected_keys = {
            "synthetic_data",
            "food",
            "compliance",
            "health"
        }

        if set(data) != expected_keys:

            raise MLFeatureBuilderError(
                "Invalid synthetic fixture structure"
            )

        self.verify_synthetic_data(
            data["synthetic_data"]
        )

        return self.build_all_features(
            food=data["food"],
            compliance=data["compliance"],
            health=data["health"],
            synthetic_data=True
        )

    # ------------------------------------------------------
    # BUILD INDIVIDUAL MODEL FEATURES
    # ------------------------------------------------------

    def build_features(
        self,
        model_name,
        supplied_features,
        *,
        synthetic_data=False
    ):

        self.verify_synthetic_data(
            synthetic_data
        )

        self.verify_model_name(
            model_name
        )

        if not isinstance(
            supplied_features,
            Mapping
        ):

            raise MLFeatureBuilderError(
                "Supplied features must be a dictionary"
            )

        # All features must be explicitly supplied.
        # Never fabricate unavailable upstream scores.
        # Never fill missing history with zero.
        # Never repeat fitted model preprocessing.

        try:

            validated = self.validator.validate_features(
                model_name,
                supplied_features,
                synthetic_data=True
            )

        except MLFeatureValidationError as error:

            raise MLFeatureBuilderError(
                f"{model_name}: {error}"
            ) from error

        return validated

    # ------------------------------------------------------
    # FOOD RECOMMENDATION
    # ------------------------------------------------------

    def build_food_features(
        self,
        supplied_features,
        *,
        synthetic_data=False
    ):

        return self.build_features(
            "food_recommendation",
            supplied_features,
            synthetic_data=synthetic_data
        )

    # ------------------------------------------------------
    # DIETARY COMPLIANCE
    # ------------------------------------------------------

    def build_compliance_features(
        self,
        supplied_features,
        *,
        synthetic_data=False
    ):

        return self.build_features(
            "dietary_compliance",
            supplied_features,
            synthetic_data=synthetic_data
        )

    # ------------------------------------------------------
    # HEALTH TREND
    # ------------------------------------------------------

    def build_health_features(
        self,
        supplied_features,
        *,
        synthetic_data=False
    ):

        return self.build_features(
            "health_trend",
            supplied_features,
            synthetic_data=synthetic_data
        )

    # ------------------------------------------------------
    # INDIVIDUAL API REQUEST PAYLOAD
    # ------------------------------------------------------

    def build_prediction_payload(
        self,
        model_name,
        supplied_features,
        *,
        synthetic_data=False
    ):

        features = self.build_features(
            model_name,
            supplied_features,
            synthetic_data=synthetic_data
        )

        return {
            "synthetic_data": True,
            "features": features
        }

    # ------------------------------------------------------
    # COMBINED API REQUEST PAYLOAD
    # ------------------------------------------------------

    def build_all_features(
        self,
        food,
        compliance,
        health,
        *,
        synthetic_data=False
    ):

        self.verify_synthetic_data(
            synthetic_data
        )

        return {
            "synthetic_data": True,

            "food": self.build_food_features(
                food,
                synthetic_data=True
            ),

            "compliance": self.build_compliance_features(
                compliance,
                synthetic_data=True
            ),

            "health": self.build_health_features(
                health,
                synthetic_data=True
            )
        }

    # ------------------------------------------------------
    # VERIFY JSON SERIALIZATION
    # ------------------------------------------------------

    @staticmethod
    def serialize_payload(payload):

        try:

            return json.dumps(
                payload,
                indent=4,
                allow_nan=False,
                ensure_ascii=False
            )

        except (TypeError, ValueError) as error:

            raise MLFeatureBuilderError(
                "Payload is not valid JSON"
            ) from error

    # ------------------------------------------------------
    # UNRESOLVED UPSTREAM FEATURES
    # ------------------------------------------------------

    def get_unresolved_features(
        self,
        model_name=None
    ):

        return self.metadata.get_unresolved_features(
            model_name
        )

    # ------------------------------------------------------
    # BUILDER STATUS
    # ------------------------------------------------------

    def get_summary(self):

        return {
            "status": "READY_FOR_OFFLINE_TESTING",
            "mode": "RESEARCH_ONLY",
            "supported_models": list(MODEL_NAMES),

            "food_feature_count": len(
                self.metadata.get_feature_names(
                    "food_recommendation"
                )
            ),

            "compliance_feature_count": len(
                self.metadata.get_feature_names(
                    "dietary_compliance"
                )
            ),

            "health_feature_count": len(
                self.metadata.get_feature_names(
                    "health_trend"
                )
            ),

            "unresolved_upstream_features": len(
                self.get_unresolved_features()
            ),

            "automatic_patient_feature_generation": False,
            "manual_preprocessing_applied": False,
            "clinical_use_allowed": False,
            "patient_predictions_allowed": False,
            "prediction_calls_performed": False
        }


# ==========================================================
# STANDALONE OFFLINE VERIFICATION
# ==========================================================

if __name__ == "__main__":

    print("=" * 65)
    print("NUTRICARE AI - SYNTHETIC ML FEATURE BUILDER")
    print("=" * 65)

    builder = MLFeatureBuilder()

    print("\nMETADATA CONNECTION: SUCCESS")

    print("\nSUPPORTED MODELS")

    for model_name in MODEL_NAMES:

        features = builder.metadata.get_feature_names(
            model_name
        )

        print(
            f"{model_name}: {len(features)} features"
        )

    # Verify safety restriction

    try:

        builder.verify_synthetic_data(False)

    except MLFeatureBuilderError:

        print(
            "\nNon-synthetic request: CORRECTLY REJECTED"
        )

    else:

        raise AssertionError(
            "Non-synthetic request was accepted"
        )

    # Verify missing feature rejection

    try:

        builder.build_food_features(
            {},
            synthetic_data=True
        )

    except MLFeatureBuilderError:

        print(
            "Missing features: CORRECTLY REJECTED"
        )

    else:

        raise AssertionError(
            "Missing features were accepted"
        )

    # Explicitly supplied synthetic compliance fixture

    compliance = {
        "health_compliance_rate": 0.8,
        "previous_week_compliance": None,
        "weekly_compliance_change": None,
        "compliance_rolling_3weeks": None,
        "compliance_rolling_4weeks": None,
        "compliance_std_4weeks": None,
        "month": 12,
        "week_of_year": 51
    }

    payload = builder.build_prediction_payload(
        "dietary_compliance",
        compliance,
        synthetic_data=True
    )

    assert len(payload["features"]) == 8

    assert payload["synthetic_data"] is True

    print("\nCOMPLIANCE PAYLOAD")

    print(
        builder.serialize_payload(payload)
    )

    print("\nCompliance payload validation: PASS")

    print("\nUNRESOLVED UPSTREAM FEATURES")

    for item in builder.get_unresolved_features():

        print(
            f"{item['model']} - {item['feature']}"
        )

    print("\nFINAL BUILDER SUMMARY")

    print(
        json.dumps(
            builder.get_summary(),
            indent=4
        )
    )

    print("\nOVERALL OFFLINE FEATURE BUILDER: PASS")
