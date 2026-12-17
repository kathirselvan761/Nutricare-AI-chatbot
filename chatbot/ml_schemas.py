
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator
)


class MLHealthResponse(BaseModel):

    model_config = ConfigDict(strict=True)

    status: Literal["healthy"]
    project: str
    total_models: Literal[3]
    loaded_models: Literal[3]
    failed_models: Literal[0]
    clinical_use_allowed: Literal[False]


class MLSafetyResponse(BaseModel):

    model_config = ConfigDict(strict=True)

    project: str
    mode: Literal["RESEARCH_ONLY"]
    clinical_deployment: Literal["NOT APPROVED"]

    clinical_use_allowed: Literal[False]
    patient_predictions_enabled: Literal[False]
    patient_consumption_allowed: Literal[False]

    research_predictions_enabled: bool
    research_authentication_required: Literal[True]

    nutrition_verification: str
    allergen_verification: str
    doctor_approval: str
    clinical_validation: str
    fresh_independent_holdout: str


class MLModelDetails(BaseModel):

    model_config = ConfigDict(strict=True)

    model_name: Literal[
        "food_recommendation",
        "dietary_compliance",
        "health_trend"
    ]

    status: Literal["LOADED"]
    algorithm: str

    task: Literal[
        "classification",
        "regression"
    ]

    feature_count: int = Field(gt=0)
    input_features: list[str]
    classes: list[int]

    prediction_supported: Literal[True]
    probability_supported: bool
    clinical_use_allowed: Literal[False]

    @model_validator(mode="after")
    def validate_features(self):

        if len(self.input_features) != self.feature_count:
            raise ValueError("Feature count mismatch")

        if len(set(self.input_features)) != self.feature_count:
            raise ValueError("Duplicate model features")

        return self


class MLServerVerification(BaseModel):

    success: bool

    mode: Literal["RESEARCH_ONLY"]

    health: MLHealthResponse

    safety: MLSafetyResponse

    models: dict[str, MLModelDetails]

    prediction_calls_allowed: Literal[False] = False

    patient_data_transmitted: Literal[False] = False

    warnings: list[str] = Field(default_factory=list)
