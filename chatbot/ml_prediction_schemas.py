
import math
from typing import Literal, Annotated

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictFloat,
    field_validator,
    model_validator
)


# ==========================================================
# NUTRICARE AI - ML PREDICTION RESPONSE SCHEMAS
# STEP 11.9.2
# RESEARCH USE ONLY
# ==========================================================

CLINICAL_USE_ALLOWED = False
PATIENT_PREDICTIONS_ALLOWED = False


Probability = Annotated[
    StrictFloat,
    Field(
        ge=0.0,
        le=1.0,
        allow_inf_nan=False
    )
]


class MLPredictionSchemaError(ValueError):
    """Raised when a prediction response is invalid."""
    pass


# ==========================================================
# COMMON RESPONSE SCHEMA
# ==========================================================

class ResearchPredictionResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False
    )

    status: Literal["SUCCESS"]

    mode: Literal["RESEARCH_ONLY"]

    clinical_use_allowed: Literal[False]

    patient_consumption_allowed: Literal[False]

    interpretation: str = Field(min_length=1)

    @field_validator(
        "clinical_use_allowed",
        "patient_consumption_allowed",
        mode="before"
    )
    @classmethod
    def validate_safety_flags(cls, value):

        if value is not False:

            raise ValueError(
                "Unsafe prediction response"
            )

        return value


# ==========================================================
# CLASSIFICATION PROBABILITY VALIDATION
# ==========================================================

def validate_probabilities(
    probabilities,
    expected_classes
):

    expected_keys = {
        str(label)
        for label in expected_classes
    }

    if set(probabilities) != expected_keys:

        raise ValueError(
            "Invalid probability class labels"
        )

    for probability in probabilities.values():

        if type(probability) not in (int, float):

            raise ValueError(
                "Invalid probability data type"
            )

        if not math.isfinite(probability):

            raise ValueError(
                "Non-finite probability"
            )

        if not 0.0 <= probability <= 1.0:

            raise ValueError(
                "Probability outside allowed range"
            )

    total = sum(probabilities.values())

    if not math.isclose(
        total,
        1.0,
        rel_tol=0.0,
        abs_tol=1e-5
    ):

        raise ValueError(
            "Class probabilities must sum to 1"
        )

    return probabilities


# ==========================================================
# MODEL 1 - FOOD RECOMMENDATION RESPONSE
# ==========================================================

class FoodPredictionResponse(
    ResearchPredictionResponse
):

    model: Literal["food_recommendation"]

    prediction: StrictInt

    input_feature_count: Literal[28]

    class_probabilities: dict[str, Probability]

    @field_validator("prediction")
    @classmethod
    def validate_prediction(cls, value):

        if value not in (0, 1):

            raise ValueError(
                "Invalid food prediction class"
            )

        return value

    @field_validator("input_feature_count", mode="before")
    @classmethod
    def validate_feature_count(cls, value):

        if type(value) is not int or value != 28:
            raise ValueError("Expected 28 input features")

        return value

    @field_validator("class_probabilities")
    @classmethod
    def validate_class_probabilities(cls, value):

        return validate_probabilities(
            value,
            (0, 1)
        )


# ==========================================================
# MODEL 2 - DIETARY COMPLIANCE RESPONSE
# ==========================================================

class CompliancePredictionResponse(
    ResearchPredictionResponse
):

    model: Literal["dietary_compliance"]

    prediction: Annotated[
        StrictFloat,
        Field(
            ge=0.0,
            le=1.0,
            allow_inf_nan=False
        )
    ]

    input_feature_count: Literal[8]

    @field_validator("input_feature_count", mode="before")
    @classmethod
    def validate_feature_count(cls, value):

        if type(value) is not int or value != 8:
            raise ValueError("Expected 8 input features")

        return value

    @property
    def compliance_percentage(self):

        return round(
            self.prediction * 100,
            2
        )


# ==========================================================
# MODEL 3 - HEALTH TREND RESPONSE
# ==========================================================

class HealthPredictionResponse(
    ResearchPredictionResponse
):

    model: Literal["health_trend"]

    prediction: StrictInt

    input_feature_count: Literal[14]

    class_probabilities: dict[str, Probability]

    @field_validator("prediction")
    @classmethod
    def validate_prediction(cls, value):

        if value not in (0, 1, 2):

            raise ValueError(
                "Invalid health prediction class"
            )

        return value

    @field_validator("input_feature_count", mode="before")
    @classmethod
    def validate_feature_count(cls, value):

        if type(value) is not int or value != 14:
            raise ValueError("Expected 14 input features")

        return value

    @field_validator("class_probabilities")
    @classmethod
    def validate_class_probabilities(cls, value):

        return validate_probabilities(
            value,
            (0, 1, 2)
        )


# ==========================================================
# COMBINED PREDICTION RESPONSE
# ==========================================================

class CombinedPredictionResponse(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False
    )

    project: Literal["NutriCare AI"]

    status: Literal["SUCCESS"]

    mode: Literal["RESEARCH_ONLY"]

    clinical_use_allowed: Literal[False]

    patient_consumption_allowed: Literal[False]

    food_recommendation: FoodPredictionResponse

    dietary_compliance: CompliancePredictionResponse

    health_trend: HealthPredictionResponse

    @field_validator(
        "clinical_use_allowed",
        "patient_consumption_allowed",
        mode="before"
    )
    @classmethod
    def validate_safety_flags(cls, value):

        if value is not False:

            raise ValueError(
                "Unsafe combined prediction response"
            )

        return value

    @model_validator(mode="after")
    def validate_total_features(self):

        total = (
            self.food_recommendation.input_feature_count
            + self.dietary_compliance.input_feature_count
            + self.health_trend.input_feature_count
        )

        if total != 50:

            raise ValueError(
                "Invalid combined feature count"
            )

        return self


# ==========================================================
# RESPONSE SCHEMA REGISTRY
# ==========================================================

PREDICTION_SCHEMAS = {
    "food_recommendation": FoodPredictionResponse,
    "dietary_compliance": CompliancePredictionResponse,
    "health_trend": HealthPredictionResponse
}


# ==========================================================
# RESPONSE VALIDATION FUNCTIONS
# ==========================================================

def validate_prediction_response(
    model_name,
    response
):

    if model_name not in PREDICTION_SCHEMAS:

        raise MLPredictionSchemaError(
            f"Unsupported model: {model_name}"
        )

    if not isinstance(response, dict):

        raise MLPredictionSchemaError(
            "Prediction response must be a JSON object"
        )

    schema = PREDICTION_SCHEMAS[model_name]

    try:

        return schema.model_validate(response)

    except ValueError as error:

        raise MLPredictionSchemaError(
            f"Invalid {model_name} prediction response"
        ) from error


def validate_combined_response(response):

    if not isinstance(response, dict):

        raise MLPredictionSchemaError(
            "Combined response must be a JSON object"
        )

    try:

        return CombinedPredictionResponse.model_validate(
            response
        )

    except ValueError as error:

        raise MLPredictionSchemaError(
            "Invalid combined prediction response"
        ) from error


# ==========================================================
# STANDALONE MOCK RESPONSE VERIFICATION
# ==========================================================

if __name__ == "__main__":

    import json

    print("=" * 65)
    print("NUTRICARE AI - ML PREDICTION SCHEMAS")
    print("=" * 65)

    common = {
        "status": "SUCCESS",
        "mode": "RESEARCH_ONLY",
        "clinical_use_allowed": False,
        "patient_consumption_allowed": False
    }

    # Mock responses only.
    # These are not actual trained model predictions.

    food_response = {
        **common,
        "model": "food_recommendation",
        "prediction": 1,
        "input_feature_count": 28,
        "class_probabilities": {
            "0": 0.30,
            "1": 0.70
        },
        "interpretation": (
            "Synthetic food ordering prediction. "
            "Not nutritional suitability."
        )
    }

    compliance_response = {
        **common,
        "model": "dietary_compliance",
        "prediction": 0.80,
        "input_feature_count": 8,
        "interpretation": (
            "Experimental dietary compliance estimate."
        )
    }

    health_response = {
        **common,
        "model": "health_trend",
        "prediction": 2,
        "input_feature_count": 14,
        "class_probabilities": {
            "0": 0.15,
            "1": 0.10,
            "2": 0.75
        },
        "interpretation": (
            "Experimental health trend class. "
            "Not a medical diagnosis."
        )
    }

    responses = {
        "food_recommendation": food_response,
        "dietary_compliance": compliance_response,
        "health_trend": health_response
    }

    for model_name, response in responses.items():

        validated = validate_prediction_response(
            model_name,
            response
        )

        print(f"\nModel: {model_name}")
        print("Mock prediction:", validated.prediction)
        print("Features:", validated.input_feature_count)
        print("Response validation: PASS")

    combined_response = {
        **common,
        "project": "NutriCare AI",
        **responses
    }

    combined = validate_combined_response(
        combined_response
    )

    print("\nCOMBINED RESPONSE VALIDATION: PASS")

    print(
        "Mock compliance percentage:",
        combined.dietary_compliance.compliance_percentage
    )

    # Unsafe response rejection

    unsafe_response = {
        **food_response,
        "clinical_use_allowed": True
    }

    try:

        validate_prediction_response(
            "food_recommendation",
            unsafe_response
        )

    except MLPredictionSchemaError:

        print(
            "\nUnsafe clinical response: CORRECTLY REJECTED"
        )

    else:

        raise AssertionError(
            "Unsafe clinical response accepted"
        )

    # Invalid probability rejection

    invalid_probability = {
        **food_response,
        "class_probabilities": {
            "0": 0.90,
            "1": 0.90
        }
    }

    try:

        validate_prediction_response(
            "food_recommendation",
            invalid_probability
        )

    except MLPredictionSchemaError:

        print(
            "Invalid probabilities: CORRECTLY REJECTED"
        )

    else:

        raise AssertionError(
            "Invalid probabilities accepted"
        )

    print("\nFINAL SUMMARY")

    print(
        json.dumps(
            {
                "status": "SUCCESS",
                "models_verified": 3,
                "combined_response_verified": True,
                "mock_responses_used": True,
                "clinical_use_allowed": False,
                "patient_predictions_allowed": False,
                "prediction_calls_performed": False
            },
            indent=4
        )
    )

    print("\nOVERALL PREDICTION SCHEMAS: PASS")
