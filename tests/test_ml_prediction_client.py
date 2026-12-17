
import copy
import json

import httpx
import pytest

from chatbot.ml_prediction_client import (
    MLResearchPredictionClient,
    MLPredictionInputError,
    MLPredictionResponseError,
    MLPredictionConnectionError,
    MLResearchDisabledError
)

from chatbot.ml_feature_builder import (
    MLFeatureBuilder,
    MLFeatureBuilderError
)

from chatbot.ml_prediction_schemas import (
    FoodPredictionResponse,
    CompliancePredictionResponse,
    HealthPredictionResponse,
    CombinedPredictionResponse
)


# ==========================================================
# NUTRICARE AI - PREDICTION CLIENT MOCK TESTS
# STEP 11.9.6
# ==========================================================

BASE_URL = (
    "https://nutricare-new-ml-model.onrender.com"
)

TEST_API_KEY = "mock_research_key_" + ("x" * 40)

MODEL_CASES = [
    (
        "predict_food",
        "/predict/food",
        "food_recommendation",
        "food",
        28,
        FoodPredictionResponse
    ),
    (
        "predict_compliance",
        "/predict/compliance",
        "dietary_compliance",
        "compliance",
        8,
        CompliancePredictionResponse
    ),
    (
        "predict_health",
        "/predict/health",
        "health_trend",
        "health",
        14,
        HealthPredictionResponse
    )
]


# ==========================================================
# MOCK SAFETY RESPONSE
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
# MOCK PREDICTION RESPONSES
# ==========================================================

@pytest.fixture
def responses():

    common = {
        "status": "SUCCESS",
        "mode": "RESEARCH_ONLY",
        "clinical_use_allowed": False,
        "patient_consumption_allowed": False
    }

    food = {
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

    compliance = {
        **common,
        "model": "dietary_compliance",
        "prediction": 0.80,
        "input_feature_count": 8,
        "interpretation": (
            "Experimental dietary compliance estimate."
        )
    }

    health = {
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

    combined = {
        **common,
        "project": "NutriCare AI",
        "food_recommendation": food,
        "dietary_compliance": compliance,
        "health_trend": health
    }

    return {
        "/predict/food": food,
        "/predict/compliance": compliance,
        "/predict/health": health,
        "/predict/all": combined
    }


# ==========================================================
# SYNTHETIC FEATURE FIXTURE
# ==========================================================

@pytest.fixture
def sample_features():

    return MLFeatureBuilder().load_sample_features()


# ==========================================================
# MOCK CLIENT FACTORY
# ==========================================================

@pytest.fixture
def create_client():

    def factory(
        handler,
        enabled=True,
        builder=None
    ):

        return MLResearchPredictionClient(
            base_url=BASE_URL,
            timeout=60,
            research_api_key=TEST_API_KEY,
            research_enabled=enabled,
            transport=httpx.MockTransport(handler),
            builder=builder
        )

    return factory


# ==========================================================
# SUCCESSFUL INDIVIDUAL PREDICTIONS
# ==========================================================

@pytest.mark.parametrize(
    "method,endpoint,model,key,count,schema",
    MODEL_CASES
)
def test_individual_prediction(
    create_client,
    safety_response,
    responses,
    sample_features,
    method,
    endpoint,
    model,
    key,
    count,
    schema
):

    requests = []

    def handler(request):

        requests.append(
            (request.method, request.url.path)
        )

        if request.url.path == "/safety":

            assert request.method == "GET"
            assert "authorization" not in request.headers

            return httpx.Response(
                200,
                json=safety_response
            )

        assert request.url.path == endpoint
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

        assert len(payload["features"]) == count

        assert payload["features"] == (
            sample_features[key]
        )

        return httpx.Response(
            200,
            json=responses[endpoint]
        )

    client = create_client(handler)

    result = getattr(client, method)()

    assert isinstance(result, schema)

    assert result.model == model

    assert result.input_feature_count == count

    assert result.clinical_use_allowed is False

    assert result.patient_consumption_allowed is False

    assert result.model_dump() == responses[endpoint]

    assert requests == [
        ("GET", "/safety"),
        ("POST", endpoint)
    ]


# ==========================================================
# SUCCESSFUL COMBINED PREDICTION
# ==========================================================

def test_combined_prediction(
    create_client,
    safety_response,
    responses,
    sample_features
):

    requests = []

    def handler(request):

        requests.append(
            (request.method, request.url.path)
        )

        if request.url.path == "/safety":

            return httpx.Response(
                200,
                json=safety_response
            )

        assert request.method == "POST"

        assert request.url.path == "/predict/all"

        assert request.headers["Authorization"] == (
            f"Bearer {TEST_API_KEY}"
        )

        payload = json.loads(request.content)

        assert payload == sample_features

        assert payload["synthetic_data"] is True

        assert len(payload["food"]) == 28

        assert len(payload["compliance"]) == 8

        assert len(payload["health"]) == 14

        return httpx.Response(
            200,
            json=responses["/predict/all"]
        )

    client = create_client(handler)

    result = client.predict_all()

    assert isinstance(
        result,
        CombinedPredictionResponse
    )

    assert result.food_recommendation.prediction == 1

    assert result.dietary_compliance.prediction == 0.80

    assert result.health_trend.prediction == 2

    assert (
        result.dietary_compliance.compliance_percentage
        == 80.0
    )

    assert result.clinical_use_allowed is False

    assert result.patient_consumption_allowed is False

    assert result.model_dump() == (
        responses["/predict/all"]
    )

    assert requests == [
        ("GET", "/safety"),
        ("POST", "/predict/all")
    ]


# ==========================================================
# ALL MODEL ENDPOINTS
# ==========================================================

def test_all_prediction_endpoints(
    create_client,
    safety_response,
    responses
):

    requests = []

    def handler(request):

        requests.append(
            (request.method, request.url.path)
        )

        if request.url.path == "/safety":

            return httpx.Response(
                200,
                json=safety_response
            )

        return httpx.Response(
            200,
            json=responses[request.url.path]
        )

    client = create_client(handler)

    food = client.predict_food()

    compliance = client.predict_compliance()

    health = client.predict_health()

    combined = client.predict_all()

    assert food.prediction == 1
    assert compliance.prediction == 0.80
    assert health.prediction == 2

    assert combined.health_trend.prediction == 2

    assert requests == [
        ("GET", "/safety"),
        ("POST", "/predict/food"),
        ("GET", "/safety"),
        ("POST", "/predict/compliance"),
        ("GET", "/safety"),
        ("POST", "/predict/health"),
        ("GET", "/safety"),
        ("POST", "/predict/all")
    ]


# ==========================================================
# UNKNOWN MODEL REJECTION
# ==========================================================

def test_unknown_model(create_client):

    def handler(request):

        raise AssertionError(
            "Unexpected network request"
        )

    client = create_client(handler)

    with pytest.raises(MLPredictionInputError):

        client.predict_model("unknown_model")


# ==========================================================
# INVALID SYNTHETIC FIXTURE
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
def test_invalid_fixture(
    create_client,
    monkeypatch,
    method
):

    builder = MLFeatureBuilder()

    def invalid_fixture():

        raise MLFeatureBuilderError(
            "Invalid synthetic fixture"
        )

    monkeypatch.setattr(
        builder,
        "load_sample_features",
        invalid_fixture
    )

    def handler(request):

        raise AssertionError(
            "Invalid fixture must not reach network"
        )

    client = create_client(
        handler,
        builder=builder
    )

    with pytest.raises(MLPredictionInputError):

        getattr(client, method)()


# ==========================================================
# WRONG MODEL RESPONSE
# ==========================================================

def test_wrong_model_response(
    create_client,
    safety_response,
    responses
):

    def handler(request):

        if request.url.path == "/safety":

            return httpx.Response(
                200,
                json=safety_response
            )

        return httpx.Response(
            200,
            json=responses["/predict/health"]
        )

    client = create_client(handler)

    with pytest.raises(MLPredictionResponseError):

        client.predict_food()


# ==========================================================
# INVALID RESPONSE CONTAINER
# ==========================================================

@pytest.mark.parametrize(
    "response",
    [
        [],
        "invalid",
        123,
        None
    ]
)
def test_invalid_response_container(
    create_client,
    safety_response,
    response
):

    def handler(request):

        if request.url.path == "/safety":

            return httpx.Response(
                200,
                json=safety_response
            )

        return httpx.Response(
            200,
            content=json.dumps(response),
            headers={
                "Content-Type": "application/json"
            }
        )

    client = create_client(handler)

    with pytest.raises(MLPredictionResponseError):

        client.predict_food()


# ==========================================================
# INVALID MODEL PREDICTION VALUES
# ==========================================================

@pytest.mark.parametrize(
    "method,endpoint,invalid_prediction",
    [
        ("predict_food", "/predict/food", 5),
        ("predict_compliance", "/predict/compliance", 1.5),
        ("predict_health", "/predict/health", 9)
    ]
)
def test_invalid_model_prediction(
    create_client,
    safety_response,
    responses,
    method,
    endpoint,
    invalid_prediction
):

    invalid_response = copy.deepcopy(
        responses[endpoint]
    )

    invalid_response["prediction"] = invalid_prediction

    def handler(request):

        if request.url.path == "/safety":

            return httpx.Response(
                200,
                json=safety_response
            )

        return httpx.Response(
            200,
            json=invalid_response
        )

    client = create_client(handler)

    with pytest.raises(MLPredictionResponseError):

        getattr(client, method)()


# ==========================================================
# INVALID COMBINED RESPONSE
# ==========================================================

@pytest.mark.parametrize(
    "model",
    [
        "food_recommendation",
        "dietary_compliance",
        "health_trend"
    ]
)
def test_incomplete_combined_response(
    create_client,
    safety_response,
    responses,
    model
):

    invalid_response = copy.deepcopy(
        responses["/predict/all"]
    )

    del invalid_response[model]

    def handler(request):

        if request.url.path == "/safety":

            return httpx.Response(
                200,
                json=safety_response
            )

        return httpx.Response(
            200,
            json=invalid_response
        )

    client = create_client(handler)

    with pytest.raises(MLPredictionResponseError):

        client.predict_all()


# ==========================================================
# UNSAFE NESTED RESPONSE
# ==========================================================

@pytest.mark.parametrize(
    "model",
    [
        "food_recommendation",
        "dietary_compliance",
        "health_trend"
    ]
)
def test_unsafe_nested_prediction(
    create_client,
    safety_response,
    responses,
    model
):

    invalid_response = copy.deepcopy(
        responses["/predict/all"]
    )

    invalid_response[model][
        "patient_consumption_allowed"
    ] = True

    def handler(request):

        if request.url.path == "/safety":

            return httpx.Response(
                200,
                json=safety_response
            )

        return httpx.Response(
            200,
            json=invalid_response
        )

    client = create_client(handler)

    with pytest.raises(MLPredictionResponseError):

        client.predict_all()


# ==========================================================
# SAFETY PERMISSION RECHECK
# ==========================================================

def test_permission_rechecked(
    create_client,
    safety_response,
    responses
):

    requests = []

    safety_checks = 0

    def handler(request):

        nonlocal safety_checks

        requests.append(
            (request.method, request.url.path)
        )

        if request.url.path == "/safety":

            safety_checks += 1

            current_safety = {
                **safety_response,
                "research_predictions_enabled": (
                    safety_checks == 1
                )
            }

            return httpx.Response(
                200,
                json=current_safety
            )

        return httpx.Response(
            200,
            json=responses[request.url.path]
        )

    client = create_client(handler)

    result = client.predict_food()

    assert result.prediction == 1

    with pytest.raises(MLResearchDisabledError):

        client.predict_health()

    assert requests == [
        ("GET", "/safety"),
        ("POST", "/predict/food"),
        ("GET", "/safety")
    ]


# ==========================================================
# NO AUTOMATIC RETRY
# ==========================================================

def test_prediction_not_retried(
    create_client,
    safety_response
):

    requests = []

    def handler(request):

        requests.append(
            (request.method, request.url.path)
        )

        if request.url.path == "/safety":

            return httpx.Response(
                200,
                json=safety_response
            )

        return httpx.Response(
            503,
            json={
                "detail": "Mock service unavailable"
            }
        )

    client = create_client(handler)

    with pytest.raises(MLPredictionConnectionError):

        client.predict_food()

    assert requests == [
        ("GET", "/safety"),
        ("POST", "/predict/food")
    ]


# ==========================================================
# REDIRECT MUST NOT BE FOLLOWED
# ==========================================================

def test_redirect_not_followed(
    create_client,
    safety_response
):

    requests = []

    def handler(request):

        requests.append(
            (request.method, request.url.host)
        )

        if request.url.path == "/safety":

            return httpx.Response(
                200,
                json=safety_response
            )

        return httpx.Response(
            307,
            headers={
                "Location": (
                    "https://example.com/predict/food"
                )
            }
        )

    client = create_client(handler)

    with pytest.raises(MLPredictionResponseError):

        client.predict_food()

    assert len(requests) == 2

    assert all(
        host == "nutricare-new-ml-model.onrender.com"
        for _, host in requests
    )


# ==========================================================
# SYNTHETIC FIXTURE INTEGRITY
# ==========================================================

def test_fixture_not_modified(
    create_client,
    safety_response,
    responses
):

    builder = MLFeatureBuilder()

    original = builder.load_sample_features()

    def handler(request):

        if request.url.path == "/safety":

            return httpx.Response(
                200,
                json=safety_response
            )

        return httpx.Response(
            200,
            json=responses["/predict/all"]
        )

    client = create_client(
        handler,
        builder=builder
    )

    client.predict_all()

    assert builder.load_sample_features() == original


# ==========================================================
# CLIENT SUMMARY SAFETY
# ==========================================================

def test_client_summary(create_client):

    def handler(request):

        raise AssertionError(
            "Summary must not perform network requests"
        )

    client = create_client(handler)

    summary = client.get_summary()

    assert summary["mode"] == "RESEARCH_ONLY"

    assert summary["synthetic_fixture_only"] is True

    assert summary["clinical_use_allowed"] is False

    assert summary["patient_predictions_allowed"] is False

    assert summary["research_api_key_configured"] is True

    assert TEST_API_KEY not in json.dumps(summary)

    assert set(summary["supported_models"]) == {
        "food_recommendation",
        "dietary_compliance",
        "health_trend"
    }
