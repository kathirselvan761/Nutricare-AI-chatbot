
"""
NutriCare AI - Offline Synthetic Prediction Provider.

Uses previously verified synthetic research outputs.

No model retraining.
No live ML prediction requests.
No Gemini API calls.
No patient data.

Not approved for clinical or patient-facing use.
"""

from copy import deepcopy
from types import MappingProxyType

from chatbot.ml_prediction_schemas import (
    MLPredictionSchemaError,
    validate_prediction_response,
    validate_combined_response,
)


# ==========================================================
# RESEARCH CONFIGURATION
# ==========================================================

RESEARCH_MODE = "RESEARCH_ONLY"

PREDICTION_SOURCE = "offline_synthetic_fixture"

CLINICAL_USE_ALLOWED = False

PATIENT_CONSUMPTION_ALLOWED = False

SUPPORTED_MODELS = (
    "food_recommendation",
    "dietary_compliance",
    "health_trend",
    "all",
)


# ==========================================================
# PROVIDER EXCEPTION
# ==========================================================

class MLResearchProviderError(RuntimeError):

    """Offline research prediction provider failure."""


# ==========================================================
# VERIFIED SYNTHETIC PREDICTION FIXTURES
# ==========================================================

FOOD_PREDICTION = MappingProxyType(
    {
        "status": "SUCCESS",
        "model": "food_recommendation",
        "prediction": 0,
        "input_feature_count": 28,
        "mode": RESEARCH_MODE,
        "clinical_use_allowed": False,
        "patient_consumption_allowed": False,
        "interpretation": (
            "Synthetic food ordering prediction. "
            "Not nutritional suitability."
        ),
        "class_probabilities": MappingProxyType(
            {
                "0": 0.5498072100749286,
                "1": 0.4501927899250714,
            }
        ),
    }
)


COMPLIANCE_PREDICTION = MappingProxyType(
    {
        "status": "SUCCESS",
        "model": "dietary_compliance",
        "prediction": 0.7350614052806902,
        "input_feature_count": 8,
        "mode": RESEARCH_MODE,
        "clinical_use_allowed": False,
        "patient_consumption_allowed": False,
        "interpretation": (
            "Experimental dietary compliance estimate."
        ),
    }
)


HEALTH_PREDICTION = MappingProxyType(
    {
        "status": "SUCCESS",
        "model": "health_trend",
        "prediction": 2,
        "input_feature_count": 14,
        "mode": RESEARCH_MODE,
        "clinical_use_allowed": False,
        "patient_consumption_allowed": False,
        "interpretation": (
            "Experimental health trend class. "
            "Not a medical diagnosis."
        ),
        "class_probabilities": MappingProxyType(
            {
                "0": 0.09148211777210236,
                "1": 0.0796983540058136,
                "2": 0.8288195133209229,
            }
        ),
    }
)


PREDICTION_FIXTURES = MappingProxyType(
    {
        "food_recommendation": FOOD_PREDICTION,
        "dietary_compliance": COMPLIANCE_PREDICTION,
        "health_trend": HEALTH_PREDICTION,
    }
)


# ==========================================================
# OFFLINE SYNTHETIC PREDICTION PROVIDER
# ==========================================================

class OfflineSyntheticPredictionProvider:

    def __init__(self):

        self._retrieval_count = 0

        self.verify_fixtures()

    # ======================================================
    # MODEL NAME VALIDATION
    # ======================================================

    @staticmethod
    def validate_model_name(model_name):

        if not isinstance(model_name, str):

            raise MLResearchProviderError(
                "Model name must be a string."
            )

        if model_name not in SUPPORTED_MODELS:

            raise MLResearchProviderError(
                "Unsupported research prediction model."
            )

        return model_name

    # ======================================================
    # FIXTURE COPYING
    # ======================================================

    @staticmethod
    def copy_fixture(model_name):

        if (
            not isinstance(model_name, str)
            or model_name not in PREDICTION_FIXTURES
        ):

            raise MLResearchProviderError(
                "Unknown synthetic prediction fixture."
            )

        fixture = dict(
            PREDICTION_FIXTURES[model_name]
        )

        if "class_probabilities" in fixture:

            fixture["class_probabilities"] = dict(
                fixture["class_probabilities"]
            )

        return deepcopy(fixture)

    # ======================================================
    # RESEARCH SAFETY VALIDATION
    # ======================================================

    @staticmethod
    def verify_prediction_safety(prediction):

        if not isinstance(prediction, dict):

            raise MLResearchProviderError(
                "Prediction must be a dictionary."
            )

        if prediction.get("status") != "SUCCESS":

            raise MLResearchProviderError(
                "Prediction status is invalid."
            )

        if prediction.get("mode") != RESEARCH_MODE:

            raise MLResearchProviderError(
                "Only research predictions are allowed."
            )

        if prediction.get(
            "clinical_use_allowed"
        ) is not False:

            raise MLResearchProviderError(
                "Clinical predictions are prohibited."
            )

        if prediction.get(
            "patient_consumption_allowed"
        ) is not False:

            raise MLResearchProviderError(
                "Patient-facing predictions "
                "are prohibited."
            )

        return True

    # ======================================================
    # INDIVIDUAL FIXTURE VALIDATION
    # ======================================================

    def validate_individual_prediction(
        self,
        model_name,
        prediction,
    ):

        self.verify_prediction_safety(
            prediction
        )

        try:

            validated = validate_prediction_response(
                model_name,
                prediction,
            )

        except MLPredictionSchemaError as exc:

            raise MLResearchProviderError(
                "Synthetic prediction validation failed."
            ) from exc

        return validated.model_dump(
            mode="python"
        )

    # ======================================================
    # BUILD INDIVIDUAL PREDICTION
    # ======================================================

    def build_individual_prediction(
        self,
        model_name,
    ):

        prediction = self.copy_fixture(
            model_name
        )

        return self.validate_individual_prediction(
            model_name,
            prediction,
        )

    # ======================================================
    # BUILD COMBINED PREDICTION
    # ======================================================

    def build_combined_prediction(self):

        combined = {
            "project": "NutriCare AI",
            "status": "SUCCESS",
            "mode": RESEARCH_MODE,
            "clinical_use_allowed": False,
            "patient_consumption_allowed": False,

            "food_recommendation": (
                self.build_individual_prediction(
                    "food_recommendation"
                )
            ),

            "dietary_compliance": (
                self.build_individual_prediction(
                    "dietary_compliance"
                )
            ),

            "health_trend": (
                self.build_individual_prediction(
                    "health_trend"
                )
            ),
        }

        self.verify_prediction_safety(
            combined
        )

        try:

            validated = validate_combined_response(
                combined
            )

        except MLPredictionSchemaError as exc:

            raise MLResearchProviderError(
                "Combined synthetic prediction "
                "validation failed."
            ) from exc

        return validated.model_dump(
            mode="python"
        )

    # ======================================================
    # MAIN PREDICTION RETRIEVAL METHOD
    # ======================================================

    def get_prediction(
        self,
        model_name,
    ):

        model_name = self.validate_model_name(
            model_name
        )

        if model_name == "all":

            prediction = (
                self.build_combined_prediction()
            )

        else:

            prediction = (
                self.build_individual_prediction(
                    model_name
                )
            )

        self._retrieval_count += 1

        return deepcopy(prediction)

    # ======================================================
    # INDIVIDUAL MODEL METHODS
    # ======================================================

    def get_food_prediction(self):

        return self.get_prediction(
            "food_recommendation"
        )

    def get_compliance_prediction(self):

        return self.get_prediction(
            "dietary_compliance"
        )

    def get_health_prediction(self):

        return self.get_prediction(
            "health_trend"
        )

    def get_all_predictions(self):

        return self.get_prediction("all")

    # ======================================================
    # FIXTURE VERIFICATION
    # ======================================================

    def verify_fixtures(self):

        for model_name in PREDICTION_FIXTURES:

            self.build_individual_prediction(
                model_name
            )

        self.build_combined_prediction()

        return True

    # ======================================================
    # RETRIEVAL COUNTER
    # ======================================================

    @property
    def retrieval_count(self):

        return self._retrieval_count

    # ======================================================
    # PROVIDER SUMMARY
    # ======================================================

    def get_summary(self):

        return {
            "status": "READY_FOR_OFFLINE_TESTING",
            "provider": (
                "OfflineSyntheticPredictionProvider"
            ),
            "prediction_source": PREDICTION_SOURCE,
            "mode": RESEARCH_MODE,
            "supported_models": SUPPORTED_MODELS,
            "total_ml_models": 3,
            "total_input_features": 50,
            "fixtures_verified": self.verify_fixtures(),
            "retrieval_count": self.retrieval_count,
            "synthetic_data": True,
            "clinical_use_allowed": False,
            "patient_consumption_allowed": False,
            "patient_data_used": False,
            "gemini_required": False,
            "live_prediction_api_required": False,
        }


# ==========================================================
# STANDALONE PROVIDER VERIFICATION
# ==========================================================

def main():

    import json
    import socket

    from unittest.mock import patch

    print("=" * 70)
    print("NUTRICARE AI - OFFLINE SYNTHETIC PREDICTION PROVIDER")
    print("=" * 70)

    provider = OfflineSyntheticPredictionProvider()

    assert provider.verify_fixtures() is True

    assert provider.retrieval_count == 0

    print("\nProvider initialization: PASS")

    print("Fixture validation: PASS")

    # ======================================================
    # INDIVIDUAL PREDICTIONS
    # ======================================================

    food = provider.get_food_prediction()

    compliance = provider.get_compliance_prediction()

    health = provider.get_health_prediction()

    assert food["prediction"] == 0

    assert food["input_feature_count"] == 28

    assert food["class_probabilities"]["0"] == (
        0.5498072100749286
    )

    print("Food prediction retrieval: PASS")

    assert compliance["prediction"] == (
        0.7350614052806902
    )

    assert compliance["input_feature_count"] == 8

    print("Compliance prediction retrieval: PASS")

    assert health["prediction"] == 2

    assert health["input_feature_count"] == 14

    assert health["class_probabilities"]["2"] == (
        0.8288195133209229
    )

    print("Health prediction retrieval: PASS")

    # ======================================================
    # COMBINED PREDICTION
    # ======================================================

    combined = provider.get_all_predictions()

    assert combined["food_recommendation"] == food

    assert combined["dietary_compliance"] == compliance

    assert combined["health_trend"] == health

    assert provider.retrieval_count == 4

    print("Combined prediction retrieval: PASS")

    print("Retrieval counter: PASS")

    # ======================================================
    # FIXTURE MUTATION PROTECTION
    # ======================================================

    modified = provider.get_food_prediction()

    modified["prediction"] = 999

    modified["class_probabilities"]["0"] = 0.0

    restored = provider.get_food_prediction()

    assert restored == food

    print("Fixture mutation protection: PASS")

    # ======================================================
    # DETERMINISTIC OUTPUT
    # ======================================================

    first = provider.get_all_predictions()

    second = provider.get_all_predictions()

    assert first == second

    assert first is not second

    assert (
        first["food_recommendation"]
        is not second["food_recommendation"]
    )

    print("Deterministic prediction output: PASS")

    # ======================================================
    # INVALID MODEL REJECTION
    # ======================================================

    invalid_models = [
        "",
        "unknown_model",
        "Food_Recommendation",
        None,
        123,
        True,
        [],
        {},
    ]

    rejected = 0

    previous_count = provider.retrieval_count

    for model_name in invalid_models:

        try:

            provider.get_prediction(model_name)

        except MLResearchProviderError:

            rejected += 1

        else:

            raise AssertionError(
                "Invalid model name accepted."
            )

    assert (
        provider.retrieval_count
        == previous_count
    )

    print(
        "Invalid model rejection:",
        f"{rejected}/{len(invalid_models)} PASS",
    )

    # ======================================================
    # UNSAFE PREDICTION REJECTION
    # ======================================================

    unsafe_fields = [
        ("clinical_use_allowed", True),
        ("clinical_use_allowed", 0),
        ("patient_consumption_allowed", True),
        ("patient_consumption_allowed", 0),
        ("mode", "CLINICAL"),
        ("status", "FAILED"),
    ]

    rejected = 0

    for field, value in unsafe_fields:

        unsafe = deepcopy(food)

        unsafe[field] = value

        try:

            provider.validate_individual_prediction(
                "food_recommendation",
                unsafe,
            )

        except MLResearchProviderError:

            rejected += 1

        else:

            raise AssertionError(
                "Unsafe prediction accepted."
            )

    print(
        "Unsafe prediction rejection:",
        f"{rejected}/{len(unsafe_fields)} PASS",
    )

    # ======================================================
    # JSON SERIALIZATION
    # ======================================================

    serialized = json.dumps(
        combined,
        allow_nan=False,
    )

    assert json.loads(serialized) == combined

    print("JSON serialization: PASS")

    # ======================================================
    # OFFLINE EXECUTION
    # ======================================================

    def reject_network(*args, **kwargs):

        raise RuntimeError(
            "Network access is prohibited."
        )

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

        offline_provider = (
            OfflineSyntheticPredictionProvider()
        )

        offline_result = (
            offline_provider.get_all_predictions()
        )

        assert offline_result == combined

    print("Offline execution: PASS")

    # ======================================================
    # FINAL SUMMARY
    # ======================================================

    summary = provider.get_summary()

    print("\n" + "=" * 70)
    print("OFFLINE PREDICTION PROVIDER SUMMARY")
    print("=" * 70)

    print("Supported ML models: 3/3")

    print("Input features: 50/50")

    print("Prediction source:", PREDICTION_SOURCE)

    print("Fixture validation: PASS")

    print("Mode: RESEARCH_ONLY")

    print("Clinical use allowed: False")

    print("Patient consumption allowed: False")

    print("Patient data used: NO")

    print("Gemini API calls: 0")

    print("Live ML API calls: 0")

    print("\nOverall verification: PASS")

    print("Provider status:", summary["status"])

    print("=" * 70)


if __name__ == "__main__":

    main()
