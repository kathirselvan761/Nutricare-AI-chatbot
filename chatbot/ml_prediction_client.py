
from urllib.parse import urlsplit

import httpx

from chatbot.ml_config import (
    ML_API_BASE_URL,
    ML_API_TIMEOUT,
    ML_RESEARCH_API_KEY,
    ML_RESEARCH_ENABLED
)

from chatbot.ml_client import MLAPIClient

from chatbot.ml_feature_builder import (
    MLFeatureBuilder,
    MLFeatureBuilderError
)

from chatbot.ml_prediction_schemas import (
    MLPredictionSchemaError,
    validate_prediction_response,
    validate_combined_response
)


# ==========================================================
# NUTRICARE AI - RESEARCH ML PREDICTION CLIENT
# STEP 11.9.3
# SYNTHETIC RESEARCH USE ONLY
# ==========================================================

CLINICAL_USE_ALLOWED = False
PATIENT_PREDICTIONS_ALLOWED = False

TRUSTED_ML_HOST = "nutricare-new-ml-model.onrender.com"

PREDICTION_ENDPOINTS = {
    "food_recommendation": "/predict/food",
    "dietary_compliance": "/predict/compliance",
    "health_trend": "/predict/health"
}

FIXTURE_KEYS = {
    "food_recommendation": "food",
    "dietary_compliance": "compliance",
    "health_trend": "health"
}


# ==========================================================
# CUSTOM EXCEPTIONS
# ==========================================================

class MLPredictionClientError(RuntimeError):
    pass


class MLResearchDisabledError(MLPredictionClientError):
    pass


class MLPredictionAuthenticationError(
    MLPredictionClientError
):
    pass


class MLPredictionConnectionError(
    MLPredictionClientError
):
    pass


class MLPredictionResponseError(
    MLPredictionClientError
):
    pass


class MLPredictionInputError(
    MLPredictionClientError
):
    pass


# ==========================================================
# RESEARCH PREDICTION CLIENT
# ==========================================================

class MLResearchPredictionClient:

    def __init__(
        self,
        base_url=None,
        timeout=None,
        research_api_key=None,
        research_enabled=None,
        transport=None,
        builder=None
    ):

        self.base_url = (
            ML_API_BASE_URL
            if base_url is None
            else base_url
        ).rstrip("/")

        self.timeout = (
            ML_API_TIMEOUT
            if timeout is None
            else timeout
        )

        self._research_api_key = (
            ML_RESEARCH_API_KEY
            if research_api_key is None
            else research_api_key
        )

        self.research_enabled = (
            ML_RESEARCH_ENABLED
            if research_enabled is None
            else research_enabled
        )

        self.transport = transport

        self.verify_configuration()

        self.builder = (
            builder
            if builder is not None
            else MLFeatureBuilder()
        )

        self.metadata_client = MLAPIClient(
            base_url=self.base_url,
            timeout=self.timeout,
            transport=self.transport
        )

    # ------------------------------------------------------
    # CONFIGURATION VALIDATION
    # ------------------------------------------------------

    def verify_configuration(self):

        parsed = urlsplit(self.base_url)

        if parsed.scheme != "https":

            raise MLPredictionClientError(
                "ML API must use HTTPS"
            )

        if (
            parsed.hostname != TRUSTED_ML_HOST
            or parsed.port not in (None, 443)
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
            or parsed.path not in ("", "/")
        ):

            raise MLPredictionClientError(
                "Invalid or untrusted ML API URL"
            )

        if (
            isinstance(self.timeout, bool)
            or not isinstance(self.timeout, (int, float))
            or not 0 < self.timeout <= 120
        ):

            raise MLPredictionClientError(
                "Timeout must be between 0 and 120 seconds"
            )

        if type(self.research_enabled) is not bool:

            raise MLPredictionClientError(
                "Research enabled must be boolean"
            )

        return True

    # ------------------------------------------------------
    # LOCAL RESEARCH PERMISSION
    # ------------------------------------------------------

    def verify_local_permission(self):

        if self.research_enabled is not True:

            raise MLResearchDisabledError(
                "Research predictions are disabled locally"
            )

        if (
            not isinstance(self._research_api_key, str)
            or len(self._research_api_key) < 32
            or any(
                char.isspace()
                for char in self._research_api_key
            )
            or not self._research_api_key.isascii()
        ):

            raise MLPredictionAuthenticationError(
                "Valid research API key is not configured"
            )

        return True

    # ------------------------------------------------------
    # SERVER RESEARCH PERMISSION
    # ------------------------------------------------------

    def verify_server_permission(self):

        try:

            safety = self.metadata_client.get_safety()

        except Exception:

            raise MLPredictionConnectionError(
                "Unable to verify ML server safety status"
            ) from None

        if safety.mode != "RESEARCH_ONLY":

            raise MLResearchDisabledError(
                "Unexpected ML server mode"
            )

        if safety.clinical_use_allowed is not False:

            raise MLResearchDisabledError(
                "Unsafe clinical permission"
            )

        if safety.patient_predictions_enabled is not False:

            raise MLResearchDisabledError(
                "Patient predictions must remain disabled"
            )

        if safety.patient_consumption_allowed is not False:

            raise MLResearchDisabledError(
                "Patient consumption must remain disabled"
            )

        if safety.research_authentication_required is not True:

            raise MLResearchDisabledError(
                "Research authentication is required"
            )

        if safety.research_predictions_enabled is not True:

            raise MLResearchDisabledError(
                "Research predictions are disabled on server"
            )

        return True

    # ------------------------------------------------------
    # COMPLETE PERMISSION CHECK
    # ------------------------------------------------------

    def verify_prediction_permission(self):

        self.verify_local_permission()

        self.verify_server_permission()

        return True

    # ------------------------------------------------------
    # HTTP PREDICTION REQUEST
    # ------------------------------------------------------

    def _post(self, endpoint, payload):

        allowed_endpoints = {
            *PREDICTION_ENDPOINTS.values(),
            "/predict/all"
        }

        if endpoint not in allowed_endpoints:

            raise MLPredictionClientError(
                "Unsupported prediction endpoint"
            )

        if payload.get("synthetic_data") is not True:

            raise MLPredictionInputError(
                "Synthetic research data is required"
            )

        self.verify_prediction_permission()

        headers = {
            "Authorization": (
                f"Bearer {self._research_api_key}"
            ),
            "Accept": "application/json",
            "Content-Type": "application/json"
        }

        try:

            with httpx.Client(
                timeout=self.timeout,
                transport=self.transport,
                follow_redirects=False,
                trust_env=False
            ) as client:

                response = client.post(
                    self.base_url + endpoint,
                    json=payload,
                    headers=headers
                )

        except httpx.TimeoutException:

            raise MLPredictionConnectionError(
                "ML prediction request timed out"
            ) from None

        except httpx.RequestError:

            raise MLPredictionConnectionError(
                "ML prediction connection failed"
            ) from None

        # Authentication errors

        if response.status_code == 401:

            raise MLPredictionAuthenticationError(
                "Research API authentication failed"
            )

        # Permission errors

        if response.status_code == 403:

            raise MLResearchDisabledError(
                "Research prediction request forbidden"
            )

        # Input errors

        if response.status_code == 422:

            raise MLPredictionInputError(
                "ML server rejected prediction features"
            )

        # Rate limit errors

        if response.status_code == 429:

            raise MLPredictionConnectionError(
                "ML server rate limit reached"
            )

        # Server errors

        if response.status_code >= 500:

            raise MLPredictionConnectionError(
                "ML prediction service unavailable"
            )

        if response.status_code != 200:

            raise MLPredictionResponseError(
                f"Unexpected HTTP status: "
                f"{response.status_code}"
            )

        try:

            data = response.json()

        except ValueError:

            raise MLPredictionResponseError(
                "ML server returned invalid JSON"
            ) from None

        if not isinstance(data, dict):

            raise MLPredictionResponseError(
                "Prediction response must be a JSON object"
            )

        return data

    # ------------------------------------------------------
    # INDIVIDUAL SYNTHETIC PREDICTION
    # ------------------------------------------------------

    def predict_model(self, model_name):

        self.verify_local_permission()

        if model_name not in PREDICTION_ENDPOINTS:

            raise MLPredictionInputError(
                f"Unsupported model: {model_name}"
            )

        # Only load the local synthetic test fixture.
        # Do not accept patient profile inputs.

        try:

            fixture = self.builder.load_sample_features()

            features = fixture[
                FIXTURE_KEYS[model_name]
            ]

            payload = self.builder.build_prediction_payload(
                model_name,
                features,
                synthetic_data=True
            )

        except MLFeatureBuilderError:

            raise MLPredictionInputError(
                "Invalid synthetic prediction fixture"
            ) from None

        response = self._post(
            PREDICTION_ENDPOINTS[model_name],
            payload
        )

        try:

            return validate_prediction_response(
                model_name,
                response
            )

        except MLPredictionSchemaError:

            raise MLPredictionResponseError(
                "Prediction response validation failed"
            ) from None

    # ------------------------------------------------------
    # MODEL 1
    # ------------------------------------------------------

    def predict_food(self):

        return self.predict_model(
            "food_recommendation"
        )

    # ------------------------------------------------------
    # MODEL 2
    # ------------------------------------------------------

    def predict_compliance(self):

        return self.predict_model(
            "dietary_compliance"
        )

    # ------------------------------------------------------
    # MODEL 3
    # ------------------------------------------------------

    def predict_health(self):

        return self.predict_model(
            "health_trend"
        )

    # ------------------------------------------------------
    # COMBINED SYNTHETIC PREDICTION
    # ------------------------------------------------------

    def predict_all(self):

        self.verify_local_permission()

        try:

            payload = self.builder.load_sample_features()

        except MLFeatureBuilderError:

            raise MLPredictionInputError(
                "Invalid combined synthetic fixture"
            ) from None

        response = self._post(
            "/predict/all",
            payload
        )

        try:

            return validate_combined_response(
                response
            )

        except MLPredictionSchemaError:

            raise MLPredictionResponseError(
                "Combined response validation failed"
            ) from None

    # ------------------------------------------------------
    # SAFE CONFIGURATION SUMMARY
    # ------------------------------------------------------

    def get_summary(self):

        return {
            "mode": "RESEARCH_ONLY",
            "base_url": self.base_url,
            "timeout": self.timeout,
            "local_research_enabled": (
                self.research_enabled
            ),
            "research_api_key_configured": bool(
                self._research_api_key
            ),
            "supported_models": list(
                PREDICTION_ENDPOINTS
            ),
            "synthetic_fixture_only": True,
            "clinical_use_allowed": False,
            "patient_predictions_allowed": False
        }


# ==========================================================
# STANDALONE OFFLINE VERIFICATION
# ==========================================================

if __name__ == "__main__":

    import json

    print("=" * 65)
    print("NUTRICARE AI - RESEARCH PREDICTION CLIENT")
    print("=" * 65)

    # Mock transport prevents any actual network requests.

    requests_received = []

    def reject_network(request):

        requests_received.append(request)

        raise AssertionError(
            "Unexpected network request"
        )

    transport = httpx.MockTransport(
        reject_network
    )

    client = MLResearchPredictionClient(
        research_enabled=False,
        research_api_key="",
        transport=transport
    )

    print("\nCLIENT INITIALIZATION: SUCCESS")

    print("\nCONFIGURATION SUMMARY")

    print(
        json.dumps(
            client.get_summary(),
            indent=4
        )
    )

    methods = {
        "Food": client.predict_food,
        "Compliance": client.predict_compliance,
        "Health": client.predict_health,
        "Combined": client.predict_all
    }

    print("\nDISABLED RESEARCH SAFETY CHECKS")

    for name, method in methods.items():

        try:

            method()

        except MLResearchDisabledError:

            print(
                f"{name}: CORRECTLY BLOCKED"
            )

        else:

            raise AssertionError(
                f"{name}: unsafe prediction allowed"
            )

    # Verify missing API key rejection.

    missing_key_client = MLResearchPredictionClient(
        research_enabled=True,
        research_api_key="",
        transport=transport
    )

    try:

        missing_key_client.predict_food()

    except MLPredictionAuthenticationError:

        print(
            "\nMissing API key: CORRECTLY REJECTED"
        )

    else:

        raise AssertionError(
            "Missing API key accepted"
        )

    assert len(requests_received) == 0

    print("\nNetwork requests performed: 0")
    print("Patient data transmitted: NO")
    print("Clinical use allowed: NO")

    print(
        "\nOVERALL RESEARCH PREDICTION CLIENT: PASS"
    )
