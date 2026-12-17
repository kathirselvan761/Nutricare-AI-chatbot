
import json

import httpx
import pytest

from chatbot.ml_prediction_client import (
    MLResearchPredictionClient,
    MLPredictionClientError,
    MLResearchDisabledError,
    MLPredictionAuthenticationError,
    MLPredictionConnectionError,
    MLPredictionResponseError,
    MLPredictionInputError
)


# ==========================================================
# NUTRICARE AI - RESEARCH PREDICTION SECURITY TESTS
# STEP 11.9.4
# MOCK REQUESTS ONLY
# ==========================================================

BASE_URL = (
    "https://nutricare-new-ml-model.onrender.com"
)

# Fake test key. Not a real API credential.
TEST_API_KEY = "mock_research_key_" + ("x" * 40)


# ==========================================================
# MOCK SERVER SAFETY RESPONSE
# ==========================================================

@pytest.fixture
def safety_response():

    return {
        "project": "NutriCare AI",
        "mode": "RESEARCH_ONLY",
        "clinical_deployment": "NOT APPROVED",
        "clinical_use_allowed": False,
        "patient_predictions_enabled": False,
        "patient_consumption_allowed": False,
        "research_predictions_enabled": True,
        "research_authentication_required": True,
        "nutrition_verification": "PENDING",
        "allergen_verification": "PENDING",
        "doctor_approval": "PENDING",
        "clinical_validation": "PENDING",
        "fresh_independent_holdout": "PENDING",
        "message": "Research prototype only."
    }


# ==========================================================
# MOCK FOOD PREDICTION RESPONSE
# ==========================================================

@pytest.fixture
def food_response():

    return {
        "status": "SUCCESS",
        "model": "food_recommendation",
        "prediction": 1,
        "input_feature_count": 28,
        "mode": "RESEARCH_ONLY",
        "clinical_use_allowed": False,
        "patient_consumption_allowed": False,
        "class_probabilities": {
            "0": 0.30,
            "1": 0.70
        },
        "interpretation": (
            "Synthetic food ordering prediction. "
            "Not nutritional suitability."
        )
    }


# ==========================================================
# MOCK CLIENT FACTORY
# ==========================================================

@pytest.fixture
def create_client():

    def factory(
        handler,
        enabled=True,
        api_key=TEST_API_KEY,
        base_url=BASE_URL,
        timeout=60
    ):

        return MLResearchPredictionClient(
            base_url=base_url,
            timeout=timeout,
            research_api_key=api_key,
            research_enabled=enabled,
            transport=httpx.MockTransport(handler)
        )

    return factory


# ==========================================================
# LOCAL RESEARCH RESTRICTIONS
# ==========================================================

@pytest.mark.parametrize(
    "method",
    [
        "predict_food",
        "predict_compliance",
        "predict_health",
        "predict_all"
    ]
)
def test_disabled_research_blocks_network(
    create_client,
    method
):

    requests = []

    def handler(request):

        requests.append(request)

        raise AssertionError(
            "Network request should be blocked"
        )

    client = create_client(
        handler,
        enabled=False
    )

    with pytest.raises(MLResearchDisabledError):

        getattr(client, method)()

    assert requests == []


# ==========================================================
# INVALID API KEY REJECTION
# ==========================================================

@pytest.mark.parametrize(
    "api_key",
    [
        "",
        "short_key",
        "x" * 31,
        "x" * 40 + " ",
        "x" * 40 + "\n",
        "x" * 40 + "\t",
        "x" * 40 + "\u00e9"
    ]
)
def test_invalid_api_key(
    create_client,
    api_key
):

    def handler(request):

        raise AssertionError(
            "Invalid key must not reach network"
        )

    client = create_client(
        handler,
        api_key=api_key
    )

    with pytest.raises(
        MLPredictionAuthenticationError
    ):

        client.predict_food()


# ==========================================================
# UNTRUSTED SERVER URL REJECTION
# ==========================================================

@pytest.mark.parametrize(
    "base_url",
    [
        "http://nutricare-new-ml-model.onrender.com",
        "https://example.com",
        "https://nutricare-new-ml-model.onrender.com.evil.com",
        BASE_URL + ":8080",
        BASE_URL + "/unexpected",
        BASE_URL + "?debug=true",
        BASE_URL + "#fragment",
        "https://user:password@nutricare-new-ml-model.onrender.com"
    ]
)
def test_untrusted_url(
    create_client,
    base_url
):

    def handler(request):

        raise AssertionError(
            "Untrusted URL must not reach network"
        )

    with pytest.raises(MLPredictionClientError):

        create_client(
            handler,
            base_url=base_url
        )


# ==========================================================
# INVALID TIMEOUT REJECTION
# ==========================================================

@pytest.mark.parametrize(
    "timeout",
    [
        0,
        -1,
        121,
        True,
        "60",
        float("nan"),
        float("inf")
    ]
)
def test_invalid_timeout(
    create_client,
    timeout
):

    def handler(request):

        raise AssertionError(
            "Invalid timeout must be rejected"
        )

    with pytest.raises(MLPredictionClientError):

        create_client(
            handler,
            timeout=timeout
        )


# ==========================================================
# SERVER RESEARCH DISABLED
# ==========================================================

def test_server_research_disabled(
    create_client,
    safety_response
):

    requests = []

    safety_response[
        "research_predictions_enabled"
    ] = False

    def handler(request):

        requests.append(
            (request.method, request.url.path)
        )

        assert request.method == "GET"

        return httpx.Response(
            200,
            json=safety_response
        )

    client = create_client(handler)

    with pytest.raises(MLResearchDisabledError):

        client.predict_food()

    assert requests == [
        ("GET", "/safety")
    ]


# ==========================================================
# UNSAFE SERVER PERMISSION
# ==========================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("clinical_use_allowed", True),
        ("patient_predictions_enabled", True),
        ("patient_consumption_allowed", True),
        ("research_authentication_required", False),
        ("mode", "CLINICAL")
    ]
)
def test_unsafe_server_permissions(
    create_client,
    safety_response,
    field,
    value
):

    requests = []

    safety_response[field] = value

    def handler(request):

        requests.append(request.method)

        assert request.method == "GET"

        return httpx.Response(
            200,
            json=safety_response
        )

    client = create_client(handler)

    with pytest.raises(
        (
            MLResearchDisabledError,
            MLPredictionConnectionError
        )
    ):

        client.predict_food()

    assert requests == ["GET"]


# ==========================================================
# AUTHORIZATION HEADER VERIFICATION
# ==========================================================

def test_bearer_authentication(
    create_client,
    safety_response,
    food_response
):

    requests = []

    def handler(request):

        requests.append(
            (request.method, request.url.path)
        )

        if request.url.path == "/safety":

            assert request.method == "GET"

            assert (
                "authorization"
                not in request.headers
            )

            return httpx.Response(
                200,
                json=safety_response
            )

        assert request.url.path == "/predict/food"

        assert request.method == "POST"

        assert request.headers["Authorization"] == (
            f"Bearer {TEST_API_KEY}"
        )

        payload = json.loads(request.content)

        assert payload["synthetic_data"] is True

        assert set(payload) == {
            "synthetic_data",
            "features"
        }

        assert len(payload["features"]) == 28

        return httpx.Response(
            200,
            json=food_response
        )

    client = create_client(handler)

    result = client.predict_food()

    assert result.prediction == 1

    assert result.clinical_use_allowed is False

    assert result.patient_consumption_allowed is False

    assert requests == [
        ("GET", "/safety"),
        ("POST", "/predict/food")
    ]


# ==========================================================
# HTTP ERROR HANDLING
# ==========================================================

@pytest.mark.parametrize(
    "status_code,expected_error",
    [
        (401, MLPredictionAuthenticationError),
        (403, MLResearchDisabledError),
        (422, MLPredictionInputError),
        (429, MLPredictionConnectionError),
        (500, MLPredictionConnectionError),
        (503, MLPredictionConnectionError),
        (404, MLPredictionResponseError),
        (307, MLPredictionResponseError)
    ]
)
def test_http_error_handling(
    create_client,
    safety_response,
    status_code,
    expected_error
):

    def handler(request):

        if request.url.path == "/safety":

            return httpx.Response(
                200,
                json=safety_response
            )

        return httpx.Response(
            status_code,
            headers={
                "Location": "https://example.com"
            },
            json={"detail": "Mock server error"}
        )

    client = create_client(handler)

    with pytest.raises(expected_error):

        client.predict_food()


# ==========================================================
# UNSAFE PREDICTION RESPONSE
# ==========================================================

@pytest.mark.parametrize(
    "field,value",
    [
        ("clinical_use_allowed", True),
        ("patient_consumption_allowed", True),
        ("mode", "CLINICAL")
    ]
)
def test_unsafe_prediction_response(
    create_client,
    safety_response,
    food_response,
    field,
    value
):

    food_response[field] = value

    def handler(request):

        if request.url.path == "/safety":

            return httpx.Response(
                200,
                json=safety_response
            )

        return httpx.Response(
            200,
            json=food_response
        )

    client = create_client(handler)

    with pytest.raises(MLPredictionResponseError):

        client.predict_food()


# ==========================================================
# SERVER SAFETY CONNECTION FAILURE
# ==========================================================

def test_safety_timeout(create_client):

    def handler(request):

        raise httpx.ReadTimeout(
            "Mock timeout",
            request=request
        )

    client = create_client(handler)

    with pytest.raises(MLPredictionConnectionError):

        client.predict_food()


# ==========================================================
# PREDICTION CONNECTION FAILURE
# ==========================================================

def test_prediction_timeout(
    create_client,
    safety_response
):

    def handler(request):

        if request.url.path == "/safety":

            return httpx.Response(
                200,
                json=safety_response
            )

        raise httpx.ReadTimeout(
            "Mock prediction timeout",
            request=request
        )

    client = create_client(handler)

    with pytest.raises(MLPredictionConnectionError):

        client.predict_food()


# ==========================================================
# INVALID JSON RESPONSE
# ==========================================================

def test_invalid_prediction_json(
    create_client,
    safety_response
):

    def handler(request):

        if request.url.path == "/safety":

            return httpx.Response(
                200,
                json=safety_response
            )

        return httpx.Response(
            200,
            content=b"invalid JSON"
        )

    client = create_client(handler)

    with pytest.raises(MLPredictionResponseError):

        client.predict_food()


# ==========================================================
# API KEY MUST NOT APPEAR IN SUMMARY
# ==========================================================

def test_api_key_not_exposed(create_client):

    def handler(request):

        raise AssertionError(
            "Unexpected network request"
        )

    client = create_client(handler)

    summary = client.get_summary()

    serialized = json.dumps(summary)

    assert TEST_API_KEY not in serialized

    assert summary[
        "research_api_key_configured"
    ] is True

    assert summary[
        "clinical_use_allowed"
    ] is False

    assert summary[
        "patient_predictions_allowed"
    ] is False


# ==========================================================
# NON-SYNTHETIC PAYLOAD REJECTION
# ==========================================================

def test_non_synthetic_payload_blocked(
    create_client
):

    def handler(request):

        raise AssertionError(
            "Non-synthetic request must be blocked"
        )

    client = create_client(handler)

    with pytest.raises(MLPredictionInputError):

        client._post(
            "/predict/food",
            {
                "synthetic_data": False,
                "features": {}
            }
        )


# ==========================================================
# UNSUPPORTED ENDPOINT REJECTION
# ==========================================================

def test_unsupported_endpoint(
    create_client
):

    def handler(request):

        raise AssertionError(
            "Unsupported endpoint must be blocked"
        )

    client = create_client(handler)

    with pytest.raises(MLPredictionClientError):

        client._post(
            "/unauthorized",
            {"synthetic_data": True}
        )
