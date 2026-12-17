
"""
NutriCare AI - ML Research Integration Service.

Developer-only offline research integration.

Responsibilities:
- Validate research requests.
- Resolve supported research questions.
- Retrieve synthetic prediction fixtures.
- Generate deterministic ML explanations.
- Validate structured research responses.

No Gemini API calls.
No live ML prediction requests.
No real patient data.
"""

from collections.abc import Mapping
from typing import Protocol

from chatbot.ml_research_schemas import (
    ResearchChatRequest,
    ResearchChatResponse,
    ResearchRoutingResult,
    ResearchSafetyStatus,
    UnsupportedResearchResponse,
    ResearchResponse,
)

from chatbot.ml_explanation_engine import (
    MLExplanationEngine,
    MLExplanationError,
)


# ==========================================================
# RESEARCH CONFIGURATION
# ==========================================================

RESEARCH_MODE = "RESEARCH_ONLY"

CLINICAL_USE_ALLOWED = False

PATIENT_CONSUMPTION_ALLOWED = False

SUPPORTED_MODELS = (
    "food_recommendation",
    "dietary_compliance",
    "health_trend",
    "all",
)

INTENT_MAPPING = {
    "food_recommendation": "food_explanation",
    "dietary_compliance": "compliance_explanation",
    "health_trend": "health_explanation",
    "all": "combined_explanation",
}


# ==========================================================
# SERVICE EXCEPTION
# ==========================================================

class MLResearchServiceError(RuntimeError):

    """Research integration service failure."""


# ==========================================================
# PROVIDER INTERFACE
# ==========================================================

class ResearchPredictionProvider(Protocol):

    def get_prediction(
        self,
        model_name: str,
    ) -> dict:

        ...


# ==========================================================
# ROUTER INTERFACE
# ==========================================================

class ResearchQuestionRouter(Protocol):

    def route(
        self,
        request: ResearchChatRequest,
    ) -> ResearchRoutingResult:

        ...


# ==========================================================
# RESEARCH INTEGRATION SERVICE
# ==========================================================

class MLResearchService:

    def __init__(
        self,
        provider: ResearchPredictionProvider,
        router: ResearchQuestionRouter,
        explanation_engine: MLExplanationEngine | None = None,
    ):

        if not callable(
            getattr(provider, "get_prediction", None)
        ):

            raise MLResearchServiceError(
                "A valid offline prediction provider "
                "is required."
            )

        if not callable(
            getattr(router, "route", None)
        ):

            raise MLResearchServiceError(
                "A valid research question router "
                "is required."
            )

        self.provider = provider

        self.router = router

        self.explanation_engine = (
            explanation_engine
            if explanation_engine is not None
            else MLExplanationEngine()
        )

    # ======================================================
    # REQUEST VALIDATION
    # ======================================================

    @staticmethod
    def validate_request(
        request,
    ) -> ResearchChatRequest:

        if isinstance(
            request,
            ResearchChatRequest,
        ):

            payload = request.model_dump()

        elif isinstance(request, Mapping):

            payload = dict(request)

        else:

            raise MLResearchServiceError(
                "Invalid research request container."
            )

        try:

            validated = (
                ResearchChatRequest.model_validate(
                    payload
                )
            )

        except ValueError as exc:

            raise MLResearchServiceError(
                "Research request validation failed."
            ) from exc

        return validated

    # ======================================================
    # RESEARCH PERMISSION
    # ======================================================

    @staticmethod
    def verify_research_permission(
        request: ResearchChatRequest,
    ):

        if request.synthetic_data is not True:

            raise MLResearchServiceError(
                "Synthetic data confirmation "
                "is required."
            )

        if request.patient_facing is not False:

            raise MLResearchServiceError(
                "Patient-facing research requests "
                "are prohibited."
            )

    # ======================================================
    # QUESTION ROUTING
    # ======================================================

    def resolve_question(
        self,
        request: ResearchChatRequest,
    ) -> ResearchRoutingResult:

        try:

            result = self.router.route(request)

            if isinstance(
                result,
                ResearchRoutingResult,
            ):

                payload = result.model_dump()

            elif isinstance(result, Mapping):

                payload = dict(result)

            else:

                raise MLResearchServiceError(
                    "Invalid routing result."
                )

            routing = (
                ResearchRoutingResult.model_validate(
                    payload
                )
            )

        except MLResearchServiceError:

            raise

        except Exception as exc:

            raise MLResearchServiceError(
                "Research question routing failed."
            ) from exc

        if routing.supported:

            if routing.model_name not in SUPPORTED_MODELS:

                raise MLResearchServiceError(
                    "Unsupported research model."
                )

            if (
                request.model_name is not None
                and request.model_name
                != routing.model_name
            ):

                raise MLResearchServiceError(
                    "Requested model and routed "
                    "model do not match."
                )

        return routing

    # ======================================================
    # OFFLINE PREDICTION RETRIEVAL
    # ======================================================

    def retrieve_prediction(
        self,
        model_name: str,
    ) -> dict:

        if model_name not in SUPPORTED_MODELS:

            raise MLResearchServiceError(
                "Unsupported prediction model."
            )

        try:

            prediction = (
                self.provider.get_prediction(
                    model_name
                )
            )

        except Exception as exc:

            raise MLResearchServiceError(
                "Offline prediction retrieval failed."
            ) from exc

        if not isinstance(prediction, dict):

            raise MLResearchServiceError(
                "Prediction provider must return "
                "a dictionary."
            )

        if prediction.get("status") != "SUCCESS":

            raise MLResearchServiceError(
                "Prediction status is not successful."
            )

        if prediction.get("mode") != RESEARCH_MODE:

            raise MLResearchServiceError(
                "Prediction is not research-only."
            )

        if prediction.get(
            "clinical_use_allowed"
        ) is not False:

            raise MLResearchServiceError(
                "Clinical prediction is prohibited."
            )

        if prediction.get(
            "patient_consumption_allowed"
        ) is not False:

            raise MLResearchServiceError(
                "Patient-facing prediction "
                "is prohibited."
            )

        return prediction

    # ======================================================
    # EXPLANATION GENERATION
    # ======================================================

    def generate_explanation(
        self,
        model_name: str,
        prediction: dict,
    ):

        try:

            if model_name == "all":

                explanation = (
                    self.explanation_engine.explain_all(
                        prediction,
                        synthetic_data=True,
                        patient_facing=False,
                    )
                )

            else:

                explanation = (
                    self.explanation_engine.explain_model(
                        model_name,
                        prediction,
                        synthetic_data=True,
                        patient_facing=False,
                    )
                )

        except MLExplanationError as exc:

            raise MLResearchServiceError(
                "Research explanation generation "
                "failed."
            ) from exc

        return explanation

    # ======================================================
    # SUCCESS RESPONSE
    # ======================================================

    @staticmethod
    def build_success_response(
        request: ResearchChatRequest,
        routing: ResearchRoutingResult,
        explanation,
    ) -> ResearchChatResponse:

        try:

            return ResearchChatResponse(
                question=request.question,
                intent=routing.intent,
                model_name=routing.model_name,
                prediction_source=(
                    "offline_synthetic_fixture"
                ),
                response=explanation.summary,
                explanation=explanation,
                safety=ResearchSafetyStatus(),
            )

        except ValueError as exc:

            raise MLResearchServiceError(
                "Research response validation failed."
            ) from exc

    # ======================================================
    # UNSUPPORTED RESPONSE
    # ======================================================

    @staticmethod
    def build_unsupported_response(
    ) -> UnsupportedResearchResponse:

        return UnsupportedResearchResponse()

    # ======================================================
    # MAIN RESEARCH CHAT METHOD
    # ======================================================

    def chat(
        self,
        request,
    ) -> ResearchResponse:

        validated_request = self.validate_request(
            request
        )

        self.verify_research_permission(
            validated_request
        )

        routing = self.resolve_question(
            validated_request
        )

        if not routing.supported:

            return self.build_unsupported_response()

        prediction = self.retrieve_prediction(
            routing.model_name
        )

        explanation = self.generate_explanation(
            routing.model_name,
            prediction,
        )

        return self.build_success_response(
            validated_request,
            routing,
            explanation,
        )

    # ======================================================
    # SERVICE SUMMARY
    # ======================================================

    def get_summary(self) -> dict:

        return {
            "status": "READY_FOR_OFFLINE_TESTING",
            "service": "NutriCare AI Research Assistant",
            "mode": RESEARCH_MODE,
            "supported_models": SUPPORTED_MODELS,
            "total_ml_models": 3,
            "clinical_use_allowed": False,
            "patient_consumption_allowed": False,
            "feature_attribution_available": False,
            "prediction_source": (
                "offline_synthetic_fixture"
            ),
            "gemini_required": False,
            "live_prediction_api_required": False,
        }


# ==========================================================
# STANDALONE SERVICE VERIFICATION
# ==========================================================

def main():

    from copy import deepcopy

    from test_ml_explanation import (
        FOOD_PREDICTION,
        COMPLIANCE_PREDICTION,
        HEALTH_PREDICTION,
    )

    print("=" * 70)
    print("NUTRICARE AI - ML RESEARCH INTEGRATION SERVICE")
    print("=" * 70)

    # ======================================================
    # TEMPORARY OFFLINE TEST PROVIDER
    # ======================================================

    class TestProvider:

        def __init__(self):

            self.calls = 0

        def get_prediction(
            self,
            model_name,
        ):

            self.calls += 1

            fixtures = {
                "food_recommendation": FOOD_PREDICTION,
                "dietary_compliance": COMPLIANCE_PREDICTION,
                "health_trend": HEALTH_PREDICTION,
            }

            if model_name == "all":

                return {
                    "project": "NutriCare AI",
                    "status": "SUCCESS",
                    "mode": "RESEARCH_ONLY",
                    "clinical_use_allowed": False,
                    "patient_consumption_allowed": False,
                    **deepcopy(fixtures),
                }

            return deepcopy(
                fixtures[model_name]
            )

    # ======================================================
    # TEMPORARY TEST ROUTER
    # ======================================================

    class TestRouter:

        def route(
            self,
            request,
        ):

            if request.model_name is None:

                return ResearchRoutingResult(
                    supported=False,
                    intent="unsupported",
                    model_name=None,
                    reason="No test model selected.",
                )

            return ResearchRoutingResult(
                supported=True,
                intent=INTENT_MAPPING[
                    request.model_name
                ],
                model_name=request.model_name,
                reason="Explicit synthetic test selection.",
            )

    provider = TestProvider()

    service = MLResearchService(
        provider=provider,
        router=TestRouter(),
    )

    print("\nService initialization: PASS")

    # ======================================================
    # INDIVIDUAL MODEL VERIFICATION
    # ======================================================

    expected_results = {
        "food_recommendation": "not_ordered",
        "dietary_compliance": 73.51,
        "health_trend": "stable",
    }

    print("\nINDIVIDUAL MODEL VERIFICATION")
    print("-" * 70)

    for model_name, expected in expected_results.items():

        result = service.chat(
            {
                "question": (
                    f"Explain the synthetic "
                    f"{model_name} prediction."
                ),
                "model_name": model_name,
                "synthetic_data": True,
            }
        )

        assert isinstance(
            result,
            ResearchChatResponse,
        )

        assert result.success is True

        assert result.model_name == model_name

        assert (
            result.response
            == result.explanation.summary
        )

        assert (
            result.safety.clinical_use_allowed
            is False
        )

        assert (
            result.safety.patient_consumption_allowed
            is False
        )

        if model_name == "dietary_compliance":

            assert (
                result.explanation.compliance_percentage
                == expected
            )

        else:

            assert (
                result.explanation.predicted_label
                == expected
            )

        print(f"{model_name}: PASS")

    # ======================================================
    # COMBINED MODEL VERIFICATION
    # ======================================================

    combined = service.chat(
        {
            "question": (
                "Explain all synthetic research predictions."
            ),
            "model_name": "all",
            "synthetic_data": True,
        }
    )

    assert combined.success is True

    assert combined.explanation.total_models == 3

    assert (
        combined.explanation.total_input_features
        == 50
    )

    print("Combined research explanation: PASS")

    # ======================================================
    # UNSUPPORTED QUESTION
    # ======================================================

    previous_calls = provider.calls

    unsupported = service.chat(
        {
            "question": "Unsupported test question.",
            "synthetic_data": True,
        }
    )

    assert isinstance(
        unsupported,
        UnsupportedResearchResponse,
    )

    assert unsupported.success is False

    assert provider.calls == previous_calls

    print("Unsupported question rejection: PASS")

    print("Unsupported prediction bypass: PASS")

    # ======================================================
    # INVALID REQUEST REJECTION
    # ======================================================

    invalid_requests = [
        {
            "question": "Explain prediction.",
            "synthetic_data": False,
        },
        {
            "question": "Explain prediction.",
            "synthetic_data": True,
            "patient_facing": True,
        },
        {
            "question": "Explain prediction.",
        },
        {
            "question": "   ",
            "synthetic_data": True,
        },
        {
            "question": "Explain prediction.",
            "synthetic_data": True,
            "patient_id": "not_allowed",
        },
        None,
    ]

    rejected = 0

    previous_calls = provider.calls

    for payload in invalid_requests:

        try:

            service.chat(payload)

        except MLResearchServiceError:

            rejected += 1

        else:

            raise AssertionError(
                "Unsafe research request accepted."
            )

    assert provider.calls == previous_calls

    print(
        "Invalid request rejection:",
        f"{rejected}/{len(invalid_requests)} PASS",
    )

    print("Unsafe prediction bypass: PASS")

    # ======================================================
    # SERIALIZATION
    # ======================================================

    restored = ResearchChatResponse.model_validate_json(
        combined.model_dump_json()
    )

    assert restored == combined

    print("JSON round-trip: PASS")

    # ======================================================
    # FINAL SUMMARY
    # ======================================================

    print("\n" + "=" * 70)
    print("RESEARCH SERVICE SUMMARY")
    print("=" * 70)

    print("Supported ML models: 3/3")

    print("Combined explanation: PASS")

    print("Total input features: 50/50")

    print(
        "Offline fixture retrievals:",
        provider.calls,
    )

    print("Mode: RESEARCH_ONLY")

    print("Clinical use allowed: False")

    print("Patient consumption allowed: False")

    print("Gemini API calls: 0")

    print("Live ML API calls: 0")

    print("Patient data used: NO")

    print("\nOverall verification: PASS")

    print(
        "Service status:",
        service.get_summary()["status"],
    )

    print("=" * 70)


if __name__ == "__main__":

    main()
