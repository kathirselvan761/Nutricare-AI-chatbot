
"""
NutriCare AI - ML Explanation Response Schemas.

Structured explanations for synthetic research predictions only.
Clinical and patient-facing usage is prohibited.
"""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictFloat,
    StrictInt,
    field_validator,
    model_validator,
)


# ==========================================================
# CONSTANTS
# ==========================================================

RESEARCH_MODE = "RESEARCH_ONLY"

CLINICAL_USE_ALLOWED = False
PATIENT_CONSUMPTION_ALLOWED = False

RESEARCH_DISCLAIMER = (
    "This explanation is based on an experimental synthetic "
    "research prediction. It is not medical advice, a diagnosis, "
    "or a clinically validated recommendation."
)

Percentage = Annotated[
    StrictFloat,
    Field(ge=0, le=100, allow_inf_nan=False)
]

NonEmptyText = Annotated[
    str,
    Field(min_length=1)
]


# ==========================================================
# BASE SCHEMA
# ==========================================================

class ExplanationBase(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
        validate_default=True,
    )

    status: Literal["SUCCESS"] = "SUCCESS"

    mode: Literal["RESEARCH_ONLY"] = "RESEARCH_ONLY"

    audience: Literal[
        "developer_research_only"
    ] = "developer_research_only"

    clinical_use_allowed: Literal[False] = False

    patient_consumption_allowed: Literal[False] = False

    feature_attribution_available: Literal[False] = False

    disclaimer: Literal[
        "This explanation is based on an experimental synthetic "
        "research prediction. It is not medical advice, a diagnosis, "
        "or a clinically validated recommendation."
    ] = RESEARCH_DISCLAIMER

    @field_validator(
        "clinical_use_allowed",
        "patient_consumption_allowed",
        "feature_attribution_available",
        mode="before",
    )
    @classmethod
    def validate_safety_flags(cls, value):

        if value is not False:
            raise ValueError(
                "Research safety flags must be False."
            )

        return value


# ==========================================================
# CLASS SCORE SCHEMA
# ==========================================================

class ClassScore(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
    )

    class_id: StrictInt

    label: NonEmptyText

    score: Annotated[
        StrictFloat,
        Field(ge=0, le=1, allow_inf_nan=False)
    ]

    percentage: Percentage

    @model_validator(mode="after")
    def validate_percentage(self):

        expected = round(self.score * 100, 2)

        if abs(self.percentage - expected) > 0.000001:
            raise ValueError(
                "Percentage does not match the raw model score."
            )

        return self


# ==========================================================
# INDIVIDUAL EXPLANATION BASE
# ==========================================================

class IndividualExplanation(ExplanationBase):

    title: NonEmptyText

    summary: NonEmptyText

    interpretation: NonEmptyText

    limitations: tuple[NonEmptyText, ...] = Field(
        min_length=1
    )

    warnings: tuple[NonEmptyText, ...] = Field(
        min_length=1
    )


# ==========================================================
# CLASSIFICATION VALIDATION
# ==========================================================

def validate_class_scores(
    scores: tuple[ClassScore, ...],
    expected_labels: dict[int, str],
    predicted_class: int,
    predicted_label: str,
) -> None:

    actual_ids = [item.class_id for item in scores]

    if len(actual_ids) != len(set(actual_ids)):
        raise ValueError("Duplicate class scores.")

    if set(actual_ids) != set(expected_labels):
        raise ValueError("Unexpected or missing classes.")

    for item in scores:

        if item.label != expected_labels[item.class_id]:
            raise ValueError("Incorrect class label.")

    if predicted_class not in expected_labels:
        raise ValueError("Invalid predicted class.")

    if predicted_label != expected_labels[predicted_class]:
        raise ValueError("Incorrect predicted label.")

    total = sum(item.score for item in scores)

    if abs(total - 1.0) > 0.00001:
        raise ValueError(
            "Classification scores must sum to one."
        )


# ==========================================================
# MODEL 1 - FOOD EXPLANATION
# ==========================================================

class FoodExplanation(IndividualExplanation):

    model: Literal[
        "food_recommendation"
    ] = "food_recommendation"

    algorithm: Literal["LightGBM"] = "LightGBM"

    task: Literal["classification"] = "classification"

    input_feature_count: Literal[28] = 28

    predicted_class: StrictInt

    predicted_label: Literal[
        "not_ordered",
        "ordered"
    ]

    class_scores: tuple[ClassScore, ...]

    probability_calibrated: Literal[False] = False

    nutritional_suitability_verified: Literal[False] = False

    @field_validator(
        "probability_calibrated",
        "nutritional_suitability_verified",
        mode="before",
    )
    @classmethod
    def validate_food_safety(cls, value):

        if value is not False:
            raise ValueError(
                "Food model safety flags must be False."
            )

        return value

    @model_validator(mode="after")
    def validate_food_classes(self):

        validate_class_scores(
            scores=self.class_scores,
            expected_labels={
                0: "not_ordered",
                1: "ordered",
            },
            predicted_class=self.predicted_class,
            predicted_label=self.predicted_label,
        )

        return self


# ==========================================================
# MODEL 2 - COMPLIANCE EXPLANATION
# ==========================================================

class ComplianceExplanation(IndividualExplanation):

    model: Literal[
        "dietary_compliance"
    ] = "dietary_compliance"

    algorithm: Literal["LightGBM"] = "LightGBM"

    task: Literal["regression"] = "regression"

    input_feature_count: Literal[8] = 8

    prediction_period: Literal[
        "next_week"
    ] = "next_week"

    predicted_compliance: Annotated[
        StrictFloat,
        Field(ge=0, le=1, allow_inf_nan=False)
    ]

    compliance_percentage: Percentage

    @model_validator(mode="after")
    def validate_compliance_percentage(self):

        expected = round(
            self.predicted_compliance * 100,
            2,
        )

        if abs(
            self.compliance_percentage - expected
        ) > 0.000001:

            raise ValueError(
                "Compliance percentage does not match prediction."
            )

        return self


# ==========================================================
# MODEL 3 - HEALTH TREND EXPLANATION
# ==========================================================

class HealthExplanation(IndividualExplanation):

    model: Literal[
        "health_trend"
    ] = "health_trend"

    algorithm: Literal["XGBoost"] = "XGBoost"

    task: Literal["classification"] = "classification"

    input_feature_count: Literal[14] = 14

    prediction_period: Literal[
        "next_quarter"
    ] = "next_quarter"

    predicted_class: StrictInt

    predicted_label: Literal[
        "declining",
        "improving",
        "stable"
    ]

    class_scores: tuple[ClassScore, ...]

    probability_calibrated: Literal[False] = False

    full_leakage_clearance: Literal[False] = False

    @field_validator(
        "probability_calibrated",
        "full_leakage_clearance",
        mode="before",
    )
    @classmethod
    def validate_health_safety(cls, value):

        if value is not False:
            raise ValueError(
                "Health model safety flags must be False."
            )

        return value

    @model_validator(mode="after")
    def validate_health_classes(self):

        validate_class_scores(
            scores=self.class_scores,
            expected_labels={
                0: "declining",
                1: "improving",
                2: "stable",
            },
            predicted_class=self.predicted_class,
            predicted_label=self.predicted_label,
        )

        return self


# ==========================================================
# COMBINED EXPLANATION
# ==========================================================

class CombinedExplanation(ExplanationBase):

    project: Literal["NutriCare AI"] = "NutriCare AI"

    title: NonEmptyText

    summary: NonEmptyText

    total_models: Literal[3] = 3

    total_input_features: Literal[50] = 50

    food_recommendation: FoodExplanation

    dietary_compliance: ComplianceExplanation

    health_trend: HealthExplanation

    limitations: tuple[NonEmptyText, ...] = Field(
        min_length=1
    )

    warnings: tuple[NonEmptyText, ...] = Field(
        min_length=1
    )

    @model_validator(mode="after")
    def validate_combined_explanation(self):

        total = (
            self.food_recommendation.input_feature_count
            + self.dietary_compliance.input_feature_count
            + self.health_trend.input_feature_count
        )

        if total != self.total_input_features:
            raise ValueError(
                "Combined feature count mismatch."
            )

        return self


# ==========================================================
# SCHEMA REGISTRY
# ==========================================================

EXPLANATION_SCHEMAS = {
    "food_recommendation": FoodExplanation,
    "dietary_compliance": ComplianceExplanation,
    "health_trend": HealthExplanation,
}


# ==========================================================
# MODULE VERIFICATION
# ==========================================================

if __name__ == "__main__":

    print("=" * 65)
    print("NUTRICARE AI - ML EXPLANATION SCHEMAS")
    print("=" * 65)

    score = ClassScore(
        class_id=0,
        label="not_ordered",
        score=0.55,
        percentage=55.0,
    )

    assert score.percentage == 55.0

    print("\nClass score validation: PASS")

    for model_name, schema in EXPLANATION_SCHEMAS.items():

        schema.model_json_schema()

        print(f"Schema: {model_name} - PASS")

    CombinedExplanation.model_json_schema()

    print("Combined explanation schema: PASS")

    print("\nMode:", RESEARCH_MODE)
    print("Supported models:", len(EXPLANATION_SCHEMAS))
    print("Clinical use allowed:", CLINICAL_USE_ALLOWED)
    print("Patient consumption allowed:", PATIENT_CONSUMPTION_ALLOWED)

    print("Gemini API calls: 0")
    print("ML prediction API calls: 0")

    print("\nOverall verification: PASS")
    print("=" * 65)
