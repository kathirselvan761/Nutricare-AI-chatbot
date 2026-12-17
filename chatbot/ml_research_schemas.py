
"""
NutriCare AI - Research ML Integration Schemas.

Developer-only research integration.
Synthetic data only.

Not approved for clinical or patient-facing use.
"""

from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from chatbot.ml_explanation_schemas import (
    FoodExplanation,
    ComplianceExplanation,
    HealthExplanation,
    CombinedExplanation,
)


# ==========================================================
# RESEARCH CONFIGURATION
# ==========================================================

RESEARCH_MODE = "RESEARCH_ONLY"

CLINICAL_USE_ALLOWED = False

PATIENT_CONSUMPTION_ALLOWED = False

MAX_RESEARCH_QUESTION_LENGTH = 1000

RESEARCH_DISCLAIMER = (
    "This response uses experimental synthetic research "
    "predictions. It is intended for developer research "
    "only and must not be used for medical diagnosis, "
    "treatment, or patient-facing recommendations."
)


# ==========================================================
# SUPPORTED RESEARCH TYPES
# ==========================================================

ResearchModelName = Literal[
    "food_recommendation",
    "dietary_compliance",
    "health_trend",
    "all",
]

ResearchIntent = Literal[
    "food_explanation",
    "compliance_explanation",
    "health_explanation",
    "combined_explanation",
    "unsupported",
]

PredictionSource = Literal[
    "offline_synthetic_fixture",
]

NonEmptyText = Annotated[
    str,
    Field(min_length=1),
]

ExplanationPayload = (
    FoodExplanation
    | ComplianceExplanation
    | HealthExplanation
    | CombinedExplanation
)


# ==========================================================
# BASE SCHEMA
# ==========================================================

class ResearchBaseSchema(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        validate_default=True,
        allow_inf_nan=False,
    )


# ==========================================================
# RESEARCH REQUEST
# ==========================================================

class ResearchChatRequest(ResearchBaseSchema):

    question: str = Field(
        min_length=1,
        max_length=MAX_RESEARCH_QUESTION_LENGTH,
    )

    model_name: ResearchModelName | None = None

    synthetic_data: Literal[True]

    patient_facing: Literal[False] = False

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):

        value = value.strip()

        if not value:

            raise ValueError(
                "Research question cannot be empty."
            )

        return value

    @field_validator(
        "synthetic_data",
        mode="before",
    )
    @classmethod
    def validate_synthetic_data(cls, value):

        if value is not True:

            raise ValueError(
                "Explicit synthetic data confirmation "
                "is required."
            )

        return value

    @field_validator(
        "patient_facing",
        mode="before",
    )
    @classmethod
    def validate_patient_facing(cls, value):

        if value is not False:

            raise ValueError(
                "Patient-facing research requests "
                "are prohibited."
            )

        return value


# ==========================================================
# RESEARCH ROUTING RESULT
# ==========================================================

class ResearchRoutingResult(ResearchBaseSchema):

    supported: bool

    intent: ResearchIntent

    model_name: ResearchModelName | None = None

    reason: NonEmptyText

    @model_validator(mode="after")
    def validate_routing_consistency(self):

        expected_models = {
            "food_explanation": "food_recommendation",
            "compliance_explanation": "dietary_compliance",
            "health_explanation": "health_trend",
            "combined_explanation": "all",
        }

        if self.supported:

            if self.intent == "unsupported":

                raise ValueError(
                    "Supported routing cannot have "
                    "an unsupported intent."
                )

            expected_model = expected_models[
                self.intent
            ]

            if self.model_name != expected_model:

                raise ValueError(
                    "Intent and model name do not match."
                )

        else:

            if self.intent != "unsupported":

                raise ValueError(
                    "Unsupported routing requires "
                    "unsupported intent."
                )

            if self.model_name is not None:

                raise ValueError(
                    "Unsupported routing cannot "
                    "select a model."
                )

        return self


# ==========================================================
# RESEARCH SAFETY SCHEMA
# ==========================================================

class ResearchSafetyStatus(ResearchBaseSchema):

    mode: Literal[
        "RESEARCH_ONLY"
    ] = "RESEARCH_ONLY"

    audience: Literal[
        "developer_research_only"
    ] = "developer_research_only"

    synthetic_data: Literal[True] = True

    clinical_use_allowed: Literal[False] = False

    patient_consumption_allowed: Literal[False] = False

    feature_attribution_available: Literal[False] = False

    full_leakage_clearance: Literal[False] = False

    probability_calibration_verified: Literal[False] = False

    patient_data_used: Literal[False] = False

    gemini_used: Literal[False] = False

    live_prediction_api_used: Literal[False] = False

    @field_validator(
        "synthetic_data",
        mode="before",
    )
    @classmethod
    def require_synthetic_data(cls, value):

        if value is not True:

            raise ValueError(
                "Synthetic data must be explicitly true."
            )

        return value

    @field_validator(
        "clinical_use_allowed",
        "patient_consumption_allowed",
        "feature_attribution_available",
        "full_leakage_clearance",
        "probability_calibration_verified",
        "patient_data_used",
        "gemini_used",
        "live_prediction_api_used",
        mode="before",
    )
    @classmethod
    def require_disabled_flags(cls, value):

        if value is not False:

            raise ValueError(
                "Research safety flags must be false."
            )

        return value


# ==========================================================
# SUCCESSFUL RESEARCH RESPONSE
# ==========================================================

class ResearchChatResponse(ResearchBaseSchema):

    success: Literal[True] = True

    status: Literal["SUCCESS"] = "SUCCESS"

    chatbot_name: Literal[
        "NutriCare AI Research Assistant"
    ] = "NutriCare AI Research Assistant"

    response_type: Literal[
        "research_explanation"
    ] = "research_explanation"

    question: str = Field(
        min_length=1,
        max_length=MAX_RESEARCH_QUESTION_LENGTH,
    )

    intent: Literal[
        "food_explanation",
        "compliance_explanation",
        "health_explanation",
        "combined_explanation",
    ]

    model_name: ResearchModelName

    prediction_source: PredictionSource = (
        "offline_synthetic_fixture"
    )

    response: NonEmptyText

    explanation: ExplanationPayload

    safety: ResearchSafetyStatus = Field(
        default_factory=ResearchSafetyStatus
    )

    disclaimer: Literal[
        RESEARCH_DISCLAIMER
    ] = RESEARCH_DISCLAIMER

    @field_validator(
        "success",
        mode="before",
    )
    @classmethod
    def validate_success(cls, value):

        if value is not True:

            raise ValueError(
                "Success must be explicitly true."
            )

        return value

    @model_validator(mode="after")
    def validate_response_consistency(self):

        expected_types = {
            "food_recommendation": FoodExplanation,
            "dietary_compliance": ComplianceExplanation,
            "health_trend": HealthExplanation,
            "all": CombinedExplanation,
        }

        expected_intents = {
            "food_recommendation": "food_explanation",
            "dietary_compliance": "compliance_explanation",
            "health_trend": "health_explanation",
            "all": "combined_explanation",
        }

        expected_type = expected_types[
            self.model_name
        ]

        if not isinstance(
            self.explanation,
            expected_type,
        ):

            raise ValueError(
                "Explanation type does not match "
                "the selected research model."
            )

        if self.intent != expected_intents[
            self.model_name
        ]:

            raise ValueError(
                "Research intent and model mismatch."
            )

        if self.response != self.explanation.summary:

            raise ValueError(
                "Response must match the verified "
                "explanation summary."
            )

        explanations = [self.explanation]

        if isinstance(
            self.explanation,
            CombinedExplanation,
        ):

            explanations.extend(
                [
                    self.explanation.food_recommendation,
                    self.explanation.dietary_compliance,
                    self.explanation.health_trend,
                ]
            )

        for item in explanations:

            if item.mode != RESEARCH_MODE:

                raise ValueError(
                    "Invalid explanation mode."
                )

            if item.audience != "developer_research_only":

                raise ValueError(
                    "Invalid explanation audience."
                )

            if item.clinical_use_allowed is not False:

                raise ValueError(
                    "Clinical explanations are prohibited."
                )

            if item.patient_consumption_allowed is not False:

                raise ValueError(
                    "Patient-facing explanations "
                    "are prohibited."
                )

            if item.feature_attribution_available is not False:

                raise ValueError(
                    "Unverified feature attribution "
                    "is prohibited."
                )

            if isinstance(item, FoodExplanation):

                if (
                    item.probability_calibrated is not False
                    or item.nutritional_suitability_verified
                    is not False
                ):

                    raise ValueError(
                        "Unsupported food safety claim."
                    )

            if isinstance(item, HealthExplanation):

                if (
                    item.probability_calibrated is not False
                    or item.full_leakage_clearance is not False
                ):

                    raise ValueError(
                        "Unsupported health safety claim."
                    )

        return self


# ==========================================================
# UNSUPPORTED RESEARCH RESPONSE
# ==========================================================

class UnsupportedResearchResponse(ResearchBaseSchema):

    success: Literal[False] = False

    status: Literal[
        "UNSUPPORTED"
    ] = "UNSUPPORTED"

    response_type: Literal[
        "unsupported_research_question"
    ] = "unsupported_research_question"

    intent: Literal[
        "unsupported"
    ] = "unsupported"

    model_name: None = None

    explanation: None = None

    response: Literal[
        "This question is not supported by the "
        "offline ML research assistant."
    ] = (
        "This question is not supported by the "
        "offline ML research assistant."
    )

    safety: ResearchSafetyStatus = Field(
        default_factory=ResearchSafetyStatus
    )

    disclaimer: Literal[
        RESEARCH_DISCLAIMER
    ] = RESEARCH_DISCLAIMER

    @field_validator(
        "success",
        mode="before",
    )
    @classmethod
    def validate_failure(cls, value):

        if value is not False:

            raise ValueError(
                "Unsupported responses cannot "
                "report success."
            )

        return value


# ==========================================================
# RESEARCH RESPONSE UNION
# ==========================================================

ResearchResponse = (
    ResearchChatResponse
    | UnsupportedResearchResponse
)


# ==========================================================
# MODULE VERIFICATION
# ==========================================================

def main():

    print("=" * 65)
    print("NUTRICARE AI - RESEARCH INTEGRATION SCHEMAS")
    print("=" * 65)

    request = ResearchChatRequest(
        question="Explain the food ordering prediction.",
        model_name="food_recommendation",
        synthetic_data=True,
    )

    assert request.synthetic_data is True

    print("Research request schema: PASS")

    routing = ResearchRoutingResult(
        supported=True,
        intent="food_explanation",
        model_name="food_recommendation",
        reason="Supported research question.",
    )

    assert routing.supported is True

    print("Research routing schema: PASS")

    safety = ResearchSafetyStatus()

    assert safety.clinical_use_allowed is False

    assert safety.patient_consumption_allowed is False

    print("Research safety schema: PASS")

    unsupported = UnsupportedResearchResponse()

    assert unsupported.success is False

    assert unsupported.explanation is None

    print("Unsupported response schema: PASS")

    ResearchChatResponse.model_json_schema()

    print("Research response schema generation: PASS")

    invalid_requests = [
        {
            "question": "Explain food prediction.",
            "synthetic_data": False,
        },
        {
            "question": "Explain food prediction.",
            "synthetic_data": True,
            "patient_facing": True,
        },
        {
            "question": "Explain food prediction.",
            "synthetic_data": 1,
        },
        {
            "question": "   ",
            "synthetic_data": True,
        },
        {
            "question": "Explain food prediction.",
        },
        {
            "question": "Explain food prediction.",
            "synthetic_data": True,
            "patient_id": "not_allowed",
        },
    ]

    rejected = 0

    for payload in invalid_requests:

        try:

            ResearchChatRequest.model_validate(
                payload
            )

        except ValueError:

            rejected += 1

        else:

            raise AssertionError(
                "Unsafe request was accepted."
            )

    print(
        "Invalid request rejection:",
        f"{rejected}/{len(invalid_requests)} PASS",
    )

    print("\nRESEARCH SAFETY STATUS")

    print("Mode:", safety.mode)

    print(
        "Clinical use allowed:",
        safety.clinical_use_allowed,
    )

    print(
        "Patient consumption allowed:",
        safety.patient_consumption_allowed,
    )

    print(
        "Live prediction API used:",
        safety.live_prediction_api_used,
    )

    print("Gemini used:", safety.gemini_used)

    print("\nOverall verification: PASS")

    print("=" * 65)


if __name__ == "__main__":

    main()
