
"""
NutriCare AI - ML Prediction Explanation Engine.

Converts validated synthetic research predictions into
deterministic structured explanations.

No live prediction requests.
No Gemini API requests.
No clinical or patient-facing usage.
"""

from collections.abc import Mapping

from chatbot.ml_prediction_schemas import (
    FoodPredictionResponse,
    CompliancePredictionResponse,
    HealthPredictionResponse,
    CombinedPredictionResponse,
    MLPredictionSchemaError,
    validate_prediction_response,
    validate_combined_response,
)

from chatbot.ml_explanation_schemas import (
    ClassScore,
    FoodExplanation,
    ComplianceExplanation,
    HealthExplanation,
    CombinedExplanation,
)

from chatbot.ml_explanation_templates import (
    FOOD_CLASS_LABELS,
    HEALTH_CLASS_LABELS,
    COMBINED_TITLE,
    COMBINED_LIMITATIONS,
    COMBINED_WARNINGS,
    get_food_label,
    get_health_label,
    get_model_title,
    get_model_interpretation,
    get_model_limitations,
    get_model_warnings,
    build_food_summary,
    build_compliance_summary,
    build_health_summary,
    build_combined_summary,
    to_percentage,
)

from chatbot.ml_feature_metadata import get_ml_metadata


# ==========================================================
# CONSTANTS
# ==========================================================

RESEARCH_MODE = "RESEARCH_ONLY"

CLINICAL_USE_ALLOWED = False

PATIENT_CONSUMPTION_ALLOWED = False

FEATURE_ATTRIBUTION_AVAILABLE = False

SUPPORTED_MODELS = (
    "food_recommendation",
    "dietary_compliance",
    "health_trend",
)


# ==========================================================
# CUSTOM EXCEPTION
# ==========================================================

class MLExplanationError(ValueError):
    """Raised when an explanation cannot be safely generated."""


# ==========================================================
# MAIN EXPLANATION ENGINE
# ==========================================================

class MLExplanationEngine:

    def __init__(self, metadata=None):

        self.metadata = (
            metadata
            if metadata is not None
            else get_ml_metadata()
        )

        self.verify_metadata_consistency()


    # ======================================================
    # METADATA VALIDATION
    # ======================================================

    @staticmethod
    def normalize_class_mapping(mapping):

        if not isinstance(mapping, Mapping):
            raise MLExplanationError(
                "Invalid metadata class mapping."
            )

        normalized = {}

        for key, value in mapping.items():

            # Support class ID -> label mappings.

            if (
                type(key) is int
                or (
                    isinstance(key, str)
                    and key.isdigit()
                )
            ):

                class_id = int(key)

                if not isinstance(value, str):
                    raise MLExplanationError(
                        "Invalid metadata class label."
                    )

                label = value

            # Support label -> class ID mappings.

            elif (
                isinstance(key, str)
                and type(value) is int
            ):

                class_id = value
                label = key

            else:

                raise MLExplanationError(
                    "Unsupported metadata mapping format."
                )

            if class_id in normalized:

                raise MLExplanationError(
                    "Duplicate metadata class ID."
                )

            normalized[class_id] = label

        return normalized


    def verify_metadata_consistency(self):

        food_mapping = self.normalize_class_mapping(
            self.metadata.get_class_mapping(
                "food_recommendation"
            )
        )

        health_mapping = self.normalize_class_mapping(
            self.metadata.get_class_mapping(
                "health_trend"
            )
        )

        if food_mapping != dict(FOOD_CLASS_LABELS):

            raise MLExplanationError(
                "Food metadata and template labels do not match."
            )

        if health_mapping != dict(HEALTH_CLASS_LABELS):

            raise MLExplanationError(
                "Health metadata and template labels do not match."
            )

        expected_counts = {
            "food_recommendation": 28,
            "dietary_compliance": 8,
            "health_trend": 14,
        }

        for model_name, count in expected_counts.items():

            features = self.metadata.get_feature_names(
                model_name
            )

            if len(features) != count:

                raise MLExplanationError(
                    f"Feature count mismatch: {model_name}"
                )

        return True


    # ======================================================
    # RESEARCH PERMISSION VALIDATION
    # ======================================================

    @staticmethod
    def verify_research_permission(
        *,
        synthetic_data=False,
        patient_facing=False,
    ):

        if synthetic_data is not True:

            raise MLExplanationError(
                "Explicit synthetic research data confirmation "
                "is required."
            )

        if patient_facing is not False:

            raise MLExplanationError(
                "Patient-facing explanations are prohibited."
            )

        return True


    # ======================================================
    # PREDICTION VALIDATION
    # ======================================================

    @staticmethod
    def prepare_prediction_data(prediction):

        if isinstance(
            prediction,
            (
                FoodPredictionResponse,
                CompliancePredictionResponse,
                HealthPredictionResponse,
                CombinedPredictionResponse,
            ),
        ):

            return prediction.model_dump()

        if isinstance(prediction, dict):

            return prediction

        raise MLExplanationError(
            "Prediction must be a supported response object "
            "or dictionary."
        )


    def validate_prediction(
        self,
        model_name,
        prediction,
    ):

        if model_name not in SUPPORTED_MODELS:

            raise MLExplanationError(
                "Unsupported prediction model."
            )

        data = self.prepare_prediction_data(
            prediction
        )

        try:

            return validate_prediction_response(
                model_name,
                data,
            )

        except MLPredictionSchemaError as exc:

            raise MLExplanationError(
                "Prediction response validation failed."
            ) from exc


    def validate_combined_prediction(
        self,
        prediction,
    ):

        data = self.prepare_prediction_data(
            prediction
        )

        try:

            return validate_combined_response(
                data
            )

        except MLPredictionSchemaError as exc:

            raise MLExplanationError(
                "Combined prediction validation failed."
            ) from exc


    # ======================================================
    # CLASS SCORE BUILDER
    # ======================================================

    @staticmethod
    def build_class_scores(
        probabilities,
        labels,
    ):

        scores = []

        for class_id in sorted(labels):

            score = probabilities[str(class_id)]

            scores.append(
                ClassScore(
                    class_id=class_id,
                    label=labels[class_id],
                    score=float(score),
                    percentage=to_percentage(score),
                )
            )

        return tuple(scores)


    # ======================================================
    # COMMON EXPLANATION FIELDS
    # ======================================================

    @staticmethod
    def get_common_fields(model_name):

        return {
            "title": get_model_title(
                model_name
            ),
            "interpretation": get_model_interpretation(
                model_name
            ),
            "limitations": get_model_limitations(
                model_name
            ),
            "warnings": get_model_warnings(
                model_name
            ),
        }


    # ======================================================
    # MODEL 1 - FOOD EXPLANATION
    # ======================================================

    def explain_food(
        self,
        prediction,
        *,
        synthetic_data=False,
        patient_facing=False,
    ):

        self.verify_research_permission(
            synthetic_data=synthetic_data,
            patient_facing=patient_facing,
        )

        result = self.validate_prediction(
            "food_recommendation",
            prediction,
        )

        predicted_class = result.prediction

        predicted_score = result.class_probabilities[
            str(predicted_class)
        ]

        return FoodExplanation(
            **self.get_common_fields(
                "food_recommendation"
            ),

            summary=build_food_summary(
                predicted_class,
                predicted_score,
            ),

            input_feature_count=(
                result.input_feature_count
            ),

            predicted_class=predicted_class,

            predicted_label=get_food_label(
                predicted_class
            ),

            class_scores=self.build_class_scores(
                result.class_probabilities,
                FOOD_CLASS_LABELS,
            ),
        )


    # ======================================================
    # MODEL 2 - COMPLIANCE EXPLANATION
    # ======================================================

    def explain_compliance(
        self,
        prediction,
        *,
        synthetic_data=False,
        patient_facing=False,
    ):

        self.verify_research_permission(
            synthetic_data=synthetic_data,
            patient_facing=patient_facing,
        )

        result = self.validate_prediction(
            "dietary_compliance",
            prediction,
        )

        return ComplianceExplanation(
            **self.get_common_fields(
                "dietary_compliance"
            ),

            summary=build_compliance_summary(
                result.prediction
            ),

            input_feature_count=(
                result.input_feature_count
            ),

            predicted_compliance=result.prediction,

            compliance_percentage=to_percentage(
                result.prediction
            ),
        )


    # ======================================================
    # MODEL 3 - HEALTH TREND EXPLANATION
    # ======================================================

    def explain_health(
        self,
        prediction,
        *,
        synthetic_data=False,
        patient_facing=False,
    ):

        self.verify_research_permission(
            synthetic_data=synthetic_data,
            patient_facing=patient_facing,
        )

        result = self.validate_prediction(
            "health_trend",
            prediction,
        )

        predicted_class = result.prediction

        predicted_score = result.class_probabilities[
            str(predicted_class)
        ]

        return HealthExplanation(
            **self.get_common_fields(
                "health_trend"
            ),

            summary=build_health_summary(
                predicted_class,
                predicted_score,
            ),

            input_feature_count=(
                result.input_feature_count
            ),

            predicted_class=predicted_class,

            predicted_label=get_health_label(
                predicted_class
            ),

            class_scores=self.build_class_scores(
                result.class_probabilities,
                HEALTH_CLASS_LABELS,
            ),
        )


    # ======================================================
    # GENERIC MODEL EXPLANATION
    # ======================================================

    def explain_model(
        self,
        model_name,
        prediction,
        *,
        synthetic_data=False,
        patient_facing=False,
    ):

        self.verify_research_permission(
            synthetic_data=synthetic_data,
            patient_facing=patient_facing,
        )

        handlers = {
            "food_recommendation": self.explain_food,
            "dietary_compliance": self.explain_compliance,
            "health_trend": self.explain_health,
        }

        if (
            not isinstance(model_name, str)
            or model_name not in handlers
        ):

            raise MLExplanationError(
                "Unsupported explanation model."
            )

        return handlers[model_name](
            prediction,
            synthetic_data=synthetic_data,
            patient_facing=patient_facing,
        )


    # ======================================================
    # COMBINED EXPLANATION
    # ======================================================

    def explain_all(
        self,
        prediction,
        *,
        synthetic_data=False,
        patient_facing=False,
    ):

        self.verify_research_permission(
            synthetic_data=synthetic_data,
            patient_facing=patient_facing,
        )

        result = self.validate_combined_prediction(
            prediction
        )

        food = self.explain_food(
            result.food_recommendation,
            synthetic_data=True,
        )

        compliance = self.explain_compliance(
            result.dietary_compliance,
            synthetic_data=True,
        )

        health = self.explain_health(
            result.health_trend,
            synthetic_data=True,
        )

        return CombinedExplanation(
            title=COMBINED_TITLE,

            summary=build_combined_summary(
                food.predicted_class,
                compliance.predicted_compliance,
                health.predicted_class,
            ),

            food_recommendation=food,

            dietary_compliance=compliance,

            health_trend=health,

            limitations=COMBINED_LIMITATIONS,

            warnings=COMBINED_WARNINGS,
        )


    # ======================================================
    # ENGINE STATUS
    # ======================================================

    def get_summary(self):

        return {
            "status": "READY_FOR_OFFLINE_TESTING",

            "mode": RESEARCH_MODE,

            "supported_models": SUPPORTED_MODELS,

            "total_models": len(
                SUPPORTED_MODELS
            ),

            "total_input_features": 50,

            "metadata_consistency_verified": (
                self.verify_metadata_consistency()
            ),

            "synthetic_confirmation_required": True,

            "clinical_use_allowed": (
                CLINICAL_USE_ALLOWED
            ),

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
    print("NUTRICARE AI - ML EXPLANATION ENGINE")
    print("=" * 65)

    engine = MLExplanationEngine()

    summary = engine.get_summary()

    print("\nEngine initialization: PASS")
    print("Metadata consistency: PASS")

    print("\nSUPPORTED MODELS")
    print("-" * 65)

    for model_name in summary["supported_models"]:

        print(f"- {model_name}")

    print("\nSAFETY CONFIGURATION")
    print("-" * 65)

    print("Mode:", summary["mode"])

    print(
        "Total models:",
        summary["total_models"],
    )

    print(
        "Total input features:",
        summary["total_input_features"],
    )

    print(
        "Synthetic confirmation required:",
        summary["synthetic_confirmation_required"],
    )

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

    # Verify default-deny safety behaviour.

    rejected = 0

    invalid_permissions = (
        {
            "synthetic_data": False,
            "patient_facing": False,
        },
        {
            "synthetic_data": True,
            "patient_facing": True,
        },
        {
            "synthetic_data": 1,
            "patient_facing": False,
        },
    )

    for permissions in invalid_permissions:

        try:

            engine.verify_research_permission(
                **permissions
            )

        except MLExplanationError:

            rejected += 1

    assert rejected == len(
        invalid_permissions
    )

    print(
        f"\nSafety rejection: "
        f"{rejected}/{len(invalid_permissions)} PASS"
    )

    print("Gemini API calls: 0")
    print("ML prediction API calls: 0")

    print("\nOverall verification: PASS")
    print("=" * 65)
