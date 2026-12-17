
import httpx

from urllib.parse import urlsplit

from chatbot.ml_config import (
    ML_API_BASE_URL,
    ML_API_TIMEOUT,
    ML_MODELS
)

from chatbot.ml_schemas import (
    MLHealthResponse,
    MLSafetyResponse,
    MLModelDetails,
    MLServerVerification
)

from chatbot.ml_feature_contract import (
    validate_feature_contract,
    validate_algorithm,
    FeatureContractError
)


# =====================================================
# NUTRICARE AI - ML API CLIENT
# Research prototype only
# Read-only server integration
# =====================================================


# =====================================================
# CUSTOM EXCEPTIONS
# =====================================================

class MLClientError(RuntimeError):
    pass


class MLConnectionError(MLClientError):
    pass


class MLResponseError(MLClientError):
    pass


class MLSafetyError(MLClientError):
    pass


# =====================================================
# ML API CLIENT
# =====================================================

class MLAPIClient:

    def __init__(
        self,
        base_url: str = ML_API_BASE_URL,
        timeout: float = ML_API_TIMEOUT,
        transport=None
    ):

        self.base_url = base_url.strip().rstrip("/")
        self.timeout = timeout
        self.transport = transport

        if not self.base_url:
            raise ValueError(
                "ML API base URL is missing"
            )

        url = urlsplit(self.base_url)

        if (
            url.scheme != "https"
            or not url.hostname
            or url.username is not None
            or url.password is not None
            or url.query
            or url.fragment
            or url.path not in ("", "/")
        ):
            raise ValueError(
                "Valid HTTPS ML server base URL required"
            )

        if not 0 < self.timeout <= 120:
            raise ValueError(
                "Invalid ML API timeout"
            )

    # =================================================
    # READ-ONLY REQUEST
    # =================================================

    def _get(self, endpoint: str) -> dict:

        allowed_endpoints = {
            "/",
            "/health",
            "/models",
            "/safety",
            "/models/food_recommendation",
            "/models/dietary_compliance",
            "/models/health_trend"
        }

        if endpoint not in allowed_endpoints:
            raise ValueError(
                "Unsupported ML endpoint"
            )

        try:

            with httpx.Client(
                timeout=self.timeout,
                follow_redirects=False,
                transport=self.transport
            ) as client:

                response = client.get(
                    self.base_url + endpoint,
                    headers={
                        "Accept": "application/json"
                    }
                )

                response.raise_for_status()

                data = response.json()

        except httpx.TimeoutException:

            raise MLConnectionError(
                "ML server request timed out"
            ) from None

        except httpx.HTTPStatusError as error:

            raise MLResponseError(
                f"ML server returned HTTP "
                f"{error.response.status_code}"
            ) from None

        except httpx.RequestError:

            raise MLConnectionError(
                "Unable to connect to ML server"
            ) from None

        except ValueError:

            raise MLResponseError(
                "Invalid JSON response from ML server"
            ) from None

        if not isinstance(data, dict):

            raise MLResponseError(
                "Expected JSON object"
            )

        if data.get("clinical_use_allowed") is not False:

            raise MLSafetyError(
                "Clinical safety flag missing or invalid"
            )

        return data

    # =================================================
    # HEALTH CHECK
    # =================================================

    def get_health(self) -> MLHealthResponse:

        data = self._get("/health")

        try:

            return MLHealthResponse(**data)

        except ValueError:

            raise MLResponseError(
                "Invalid ML health response"
            ) from None

    # =================================================
    # SAFETY CHECK
    # =================================================

    def get_safety(self) -> MLSafetyResponse:

        data = self._get("/safety")

        try:

            return MLSafetyResponse(**data)

        except ValueError:

            raise MLSafetyError(
                "ML safety verification failed"
            ) from None

    # =================================================
    # INDIVIDUAL MODEL DETAILS
    # =================================================

    def get_model_details(
        self,
        model_name: str
    ) -> MLModelDetails:

        # ---------------------------------------------
        # Validate requested model
        # ---------------------------------------------

        if model_name not in ML_MODELS:

            raise ValueError(
                "Unsupported ML model"
            )

        data = self._get(
            f"/models/{model_name}"
        )

        # ---------------------------------------------
        # Validate response schema
        # ---------------------------------------------

        try:

            model = MLModelDetails(**data)

        except ValueError:

            raise MLResponseError(
                "Invalid model details response"
            ) from None

        expected = ML_MODELS[model_name]

        # ---------------------------------------------
        # Validate model name
        # ---------------------------------------------

        if model.model_name != model_name:

            raise MLResponseError(
                "Model name mismatch"
            )

        # ---------------------------------------------
        # Validate feature count
        # ---------------------------------------------

        if model.feature_count != expected["feature_count"]:

            raise MLResponseError(
                "Unexpected model feature count"
            )

        # ---------------------------------------------
        # Validate model task
        # ---------------------------------------------

        if model.task != expected["task"]:

            raise MLResponseError(
                "Unexpected model task"
            )

        # ---------------------------------------------
        # Validate output classes
        # ---------------------------------------------

        expected_classes = expected.get(
            "classes", []
        )

        if model.classes != expected_classes:

            raise MLResponseError(
                "Unexpected model classes"
            )

        # ---------------------------------------------
        # Validate probability capability
        # ---------------------------------------------

        expected_probability = (
            expected["task"] == "classification"
        )

        if model.probability_supported != expected_probability:

            raise MLResponseError(
                "Unexpected probability capability"
            )

        # =============================================
        # STEP 11.7 - EXACT FEATURE CONTRACT VALIDATION
        # =============================================

        try:

            # Verify exact feature names and order
            validate_feature_contract(
                model_name,
                model.input_features
            )

            # Verify expected model algorithm
            validate_algorithm(
                model_name,
                model.algorithm
            )

        except FeatureContractError as error:

            raise MLResponseError(
                str(error)
            ) from None

        return model

    # =================================================
    # ALL MODEL DETAILS
    # =================================================

    def get_all_model_details(self) -> dict:

        return {
            model_name: self.get_model_details(model_name)
            for model_name in ML_MODELS
        }

    # =================================================
    # COMPLETE SERVER VERIFICATION
    # =================================================

    def verify_server(self) -> MLServerVerification:

        # Verify server health
        health = self.get_health()

        # Verify research safety restrictions
        safety = self.get_safety()

        # Verify all three model contracts
        models = self.get_all_model_details()

        warnings = []

        # ---------------------------------------------
        # Research prediction availability
        # ---------------------------------------------

        if not safety.research_predictions_enabled:

            warnings.append(
                "Research predictions are disabled "
                "on the ML server."
            )

        # ---------------------------------------------
        # Clinical safety restriction
        # ---------------------------------------------

        warnings.append(
            "Clinical and patient-facing predictions "
            "are not permitted."
        )

        # ---------------------------------------------
        # Potential target leakage detection
        # ---------------------------------------------

        health_model = models["health_trend"]

        if "health_trend" in health_model.input_features:

            warnings.append(
                "Potential target leakage: health_trend "
                "is present in Health Trend input features."
            )

        # ---------------------------------------------
        # Final verification response
        # ---------------------------------------------

        return MLServerVerification(
            success=True,
            mode="RESEARCH_ONLY",
            health=health,
            safety=safety,
            models=models,
            prediction_calls_allowed=False,
            patient_data_transmitted=False,
            warnings=warnings
        )
