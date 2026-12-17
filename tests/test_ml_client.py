
import copy

import httpx
import pytest

from chatbot.ml_client import (
    MLAPIClient,
    MLConnectionError,
    MLResponseError,
    MLSafetyError
)


# =====================================================
# 1. MOCK SERVER CONFIGURATION
# =====================================================

BASE_URL = "https://mock-nutricare.example"


FOOD_FEATURES = [
    "age",
    "calculated_bmi",
    "recorded_condition_count",
    "condition_status_unknown",
    "has_hypertension",
    "has_type2_diabetes",
    "has_high_cholesterol",
    "has_prediabetes",
    "has_anemia",
    "has_obesity",
    "has_lactose_intolerance",
    "has_pcos",
    "has_ibs",
    "has_thyroid",
    "has_gluten_intolerance",
    "hour_sin",
    "hour_cos",
    "gender",
    "activity_level",
    "fitness_goal",
    "dietary_restrictions",
    "allergies",
    "cuisine_preferences",
    "dish_name",
    "cuisine_type",
    "context_time_of_day",
    "context_day",
    "context_season"
]


COMPLIANCE_FEATURES = [
    "health_compliance_rate",
    "previous_week_compliance",
    "weekly_compliance_change",
    "compliance_rolling_3weeks",
    "compliance_rolling_4weeks",
    "compliance_std_4weeks",
    "month",
    "week_of_year"
]


HEALTH_FEATURES = [
    "current_bmi",
    "bmi_change",
    "condition_severity_change",
    "nutritional_gap_score",
    "compliance_rate",
    "compliance_improvement",
    "previous_quarter_bmi",
    "previous_quarter_compliance",
    "quarterly_bmi_difference",
    "quarterly_compliance_difference",
    "bmi_rolling_2quarters",
    "compliance_rolling_2quarters",
    "quarter",
    "health_trend"
]


# =====================================================
# 2. MOCK RESPONSE BUILDER
# =====================================================

def build_model_response(
    name,
    algorithm,
    task,
    features,
    classes
):

    return {
        "model_name": name,
        "status": "LOADED",
        "algorithm": algorithm,
        "task": task,
        "feature_count": len(features),
        "input_features": features,
        "classes": classes,
        "prediction_supported": True,
        "probability_supported": (
            task == "classification"
        ),
        "clinical_use_allowed": False
    }


@pytest.fixture
def responses():

    return {

        "/health": {
            "status": "healthy",
            "project": "NutriCare AI",
            "total_models": 3,
            "loaded_models": 3,
            "failed_models": 0,
            "clinical_use_allowed": False
        },

        "/safety": {
            "project": "NutriCare AI",
            "mode": "RESEARCH_ONLY",
            "clinical_deployment": "NOT APPROVED",
            "clinical_use_allowed": False,
            "patient_predictions_enabled": False,
            "patient_consumption_allowed": False,
            "research_predictions_enabled": False,
            "research_authentication_required": True,
            "nutrition_verification": "PENDING",
            "allergen_verification": "PENDING",
            "doctor_approval": "PENDING",
            "clinical_validation": "PENDING",
            "fresh_independent_holdout": "PENDING"
        },

        "/models/food_recommendation":
            build_model_response(
                "food_recommendation",
                "LightGBM",
                "classification",
                FOOD_FEATURES.copy(),
                [0, 1]
            ),

        "/models/dietary_compliance":
            build_model_response(
                "dietary_compliance",
                "LightGBM",
                "regression",
                COMPLIANCE_FEATURES.copy(),
                []
            ),

        "/models/health_trend":
            build_model_response(
                "health_trend",
                "XGBoost",
                "classification",
                HEALTH_FEATURES.copy(),
                [0, 1, 2]
            )
    }


# =====================================================
# 3. MOCK CLIENT
# =====================================================

def create_client(responses):

    def handler(request):

        assert request.method == "GET"
        assert not request.content
        assert "authorization" not in request.headers

        path = request.url.path

        if path not in responses:

            return httpx.Response(
                404,
                json={"detail": "Not found"}
            )

        return httpx.Response(
            200,
            json=copy.deepcopy(responses[path])
        )

    return MLAPIClient(
        base_url=BASE_URL,
        timeout=10,
        transport=httpx.MockTransport(handler)
    )


# =====================================================
# 4. SUCCESSFUL SERVER VERIFICATION
# =====================================================

def test_verify_server(responses):

    client = create_client(responses)

    result = client.verify_server()

    assert result.success is True
    assert result.mode == "RESEARCH_ONLY"
    assert result.health.loaded_models == 3
    assert len(result.models) == 3

    assert sum(
        model.feature_count
        for model in result.models.values()
    ) == 50

    assert result.prediction_calls_allowed is False
    assert result.patient_data_transmitted is False


# =====================================================
# 5. INDIVIDUAL MODEL VERIFICATION
# =====================================================

@pytest.mark.parametrize(
    "model_name, feature_count, classes",
    [
        ("food_recommendation", 28, [0, 1]),
        ("dietary_compliance", 8, []),
        ("health_trend", 14, [0, 1, 2])
    ]
)
def test_model_details(
    responses,
    model_name,
    feature_count,
    classes
):

    client = create_client(responses)

    model = client.get_model_details(model_name)

    assert model.model_name == model_name
    assert model.feature_count == feature_count
    assert model.classes == classes
    assert model.status == "LOADED"
    assert model.clinical_use_allowed is False


# =====================================================
# 6. INVALID SERVER URL
# =====================================================

@pytest.mark.parametrize(
    "url",
    [
        "",
        "http://example.com",
        "https://",
        "https://user:password@example.com",
        "https://example.com/predict"
    ]
)
def test_invalid_url(url):

    with pytest.raises(ValueError):

        MLAPIClient(base_url=url)


# =====================================================
# 7. INVALID TIMEOUT
# =====================================================

@pytest.mark.parametrize(
    "timeout",
    [0, -1, 121]
)
def test_invalid_timeout(timeout):

    with pytest.raises(ValueError):

        MLAPIClient(
            base_url=BASE_URL,
            timeout=timeout
        )


# =====================================================
# 8. HTTP ERROR HANDLING
# =====================================================

@pytest.mark.parametrize(
    "status_code",
    [401, 403, 429, 503]
)
def test_http_error(status_code):

    def handler(request):

        return httpx.Response(
            status_code,
            json={"detail": "Mock server error"}
        )

    client = MLAPIClient(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler)
    )

    with pytest.raises(
        MLResponseError,
        match=str(status_code)
    ):

        client.get_health()


# =====================================================
# 9. NETWORK AND TIMEOUT ERRORS
# =====================================================

def test_network_error():

    def handler(request):

        raise httpx.ConnectError(
            "Mock connection failure",
            request=request
        )

    client = MLAPIClient(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler)
    )

    with pytest.raises(MLConnectionError):

        client.get_health()


def test_timeout_error():

    def handler(request):

        raise httpx.ReadTimeout(
            "Mock timeout",
            request=request
        )

    client = MLAPIClient(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler)
    )

    with pytest.raises(MLConnectionError):

        client.get_health()


# =====================================================
# 10. INVALID SERVER RESPONSE
# =====================================================

def test_invalid_json():

    def handler(request):

        return httpx.Response(
            200,
            text="Invalid JSON"
        )

    client = MLAPIClient(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler)
    )

    with pytest.raises(MLResponseError):

        client.get_health()


def test_invalid_response_type():

    def handler(request):

        return httpx.Response(
            200,
            json=["invalid", "response"]
        )

    client = MLAPIClient(
        base_url=BASE_URL,
        transport=httpx.MockTransport(handler)
    )

    with pytest.raises(MLResponseError):

        client.get_health()


# =====================================================
# 11. CLINICAL SAFETY VALIDATION
# =====================================================

def test_clinical_use_enabled(responses):

    responses["/health"][
        "clinical_use_allowed"
    ] = True

    client = create_client(responses)

    with pytest.raises(MLSafetyError):

        client.get_health()


def test_missing_safety_flag(responses):

    del responses["/health"][
        "clinical_use_allowed"
    ]

    client = create_client(responses)

    with pytest.raises(MLSafetyError):

        client.get_health()


@pytest.mark.parametrize(
    "field",
    [
        "patient_predictions_enabled",
        "patient_consumption_allowed"
    ]
)
def test_patient_safety_violation(
    responses,
    field
):

    responses["/safety"][field] = True

    client = create_client(responses)

    with pytest.raises(MLSafetyError):

        client.get_safety()


# =====================================================
# 12. MODEL METADATA VALIDATION
# =====================================================

def test_feature_count_mismatch(responses):

    responses[
        "/models/food_recommendation"
    ]["feature_count"] = 27

    client = create_client(responses)

    with pytest.raises(MLResponseError):

        client.get_model_details(
            "food_recommendation"
        )


def test_duplicate_features(responses):

    features = responses[
        "/models/food_recommendation"
    ]["input_features"]

    features[1] = features[0]

    client = create_client(responses)

    with pytest.raises(MLResponseError):

        client.get_model_details(
            "food_recommendation"
        )


@pytest.mark.parametrize(
    "field, value",
    [
        ("model_name", "health_trend"),
        ("task", "regression"),
        ("classes", [0, 1, 2]),
        ("probability_supported", False)
    ]
)
def test_invalid_model_metadata(
    responses,
    field,
    value
):

    responses[
        "/models/food_recommendation"
    ][field] = value

    client = create_client(responses)

    with pytest.raises(MLResponseError):

        client.get_model_details(
            "food_recommendation"
        )


# =====================================================
# 13. UNSUPPORTED MODELS AND ENDPOINTS
# =====================================================

def test_unsupported_model(responses):

    client = create_client(responses)

    with pytest.raises(ValueError):

        client.get_model_details(
            "unknown_model"
        )


def test_unsupported_endpoint(responses):

    client = create_client(responses)

    with pytest.raises(ValueError):

        client._get("/predict/food")


# =====================================================
# 14. RESEARCH PREDICTION RESTRICTIONS
# =====================================================

def test_research_prediction_restrictions(
    responses
):

    responses["/safety"][
        "research_predictions_enabled"
    ] = True

    client = create_client(responses)

    result = client.verify_server()

    assert result.success is True

    assert (
        result.safety.research_predictions_enabled
        is True
    )

    # Client must remain read-only.
    assert result.prediction_calls_allowed is False
    assert result.patient_data_transmitted is False


# =====================================================
# 15. TARGET LEAKAGE WARNING
# =====================================================

def test_target_leakage_warning(responses):

    client = create_client(responses)

    result = client.verify_server()

    assert any(
        "Potential target leakage" in warning
        for warning in result.warnings
    )



# =====================================================
# EXACT FEATURE CONTRACT INTEGRATION TESTS
# =====================================================

def test_client_wrong_feature_name(responses):

    responses[
        "/models/food_recommendation"
    ]["input_features"][0] = "wrong_age"

    client = create_client(responses)

    with pytest.raises(MLResponseError):

        client.get_model_details(
            "food_recommendation"
        )


def test_client_wrong_feature_order(responses):

    features = responses[
        "/models/food_recommendation"
    ]["input_features"]

    features[0], features[1] = (
        features[1],
        features[0]
    )

    client = create_client(responses)

    with pytest.raises(MLResponseError):

        client.get_model_details(
            "food_recommendation"
        )


def test_client_wrong_algorithm(responses):

    responses[
        "/models/food_recommendation"
    ]["algorithm"] = "RandomForest"

    client = create_client(responses)

    with pytest.raises(MLResponseError):

        client.get_model_details(
            "food_recommendation"
        )

