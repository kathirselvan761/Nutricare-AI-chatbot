
"""
NutriCare AI - Offline Synthetic Prediction Provider Tests.

Tests:
- Provider initialization
- Individual model predictions
- Combined predictions
- Prediction accuracy against stored fixtures
- Research safety restrictions
- Invalid model rejection
- Fixture mutation protection
- Retrieval tracking
- Deterministic output
- Offline execution
- JSON serialization
"""

import json
import socket

from copy import deepcopy
from unittest.mock import patch

import pytest

from chatbot.ml_research_provider import (
    OfflineSyntheticPredictionProvider,
)


# ==========================================================
# EXPECTED FIXTURE VALUES
# ==========================================================

MODEL_NAMES = (
    "food_recommendation",
    "dietary_compliance",
    "health_trend",
)

ALL_TARGETS = (
    *MODEL_NAMES,
    "all",
)

EXPECTED_FEATURE_COUNTS = {
    "food_recommendation": 28,
    "dietary_compliance": 8,
    "health_trend": 14,
}

EXPECTED_PREDICTIONS = {
    "food_recommendation": 0,
    "dietary_compliance": 0.7350614052806902,
    "health_trend": 2,
}

EXPECTED_PROBABILITIES = {
    "food_recommendation": {
        "0": 0.5498072100749286,
        "1": 0.4501927899250714,
    },
    "health_trend": {
        "0": 0.09148211777210236,
        "1": 0.0796983540058136,
        "2": 0.8288195133209229,
    },
}


# ==========================================================
# TEST HELPERS
# ==========================================================

def as_dict(prediction):

    if isinstance(prediction, dict):

        return prediction

    if hasattr(prediction, "model_dump"):

        return prediction.model_dump()

    raise AssertionError(
        "Unexpected prediction response type."
    )


def verify_safety(payload):

    assert payload["status"] == "SUCCESS"

    assert payload["mode"] == "RESEARCH_ONLY"

    assert payload["clinical_use_allowed"] is False

    assert (
        payload["patient_consumption_allowed"]
        is False
    )


def reject_network(*args, **kwargs):

    raise AssertionError(
        "Network access is prohibited."
    )


# ==========================================================
# FIXTURES
# ==========================================================

@pytest.fixture(autouse=True)
def block_network():

    with (
        patch.object(
            socket.socket,
            "connect",
            reject_network,
        ),
        patch.object(
            socket.socket,
            "connect_ex",
            reject_network,
        ),
        patch.object(
            socket,
            "create_connection",
            reject_network,
        ),
        patch.object(
            socket,
            "getaddrinfo",
            reject_network,
        ),
    ):

        yield


@pytest.fixture
def provider():

    return OfflineSyntheticPredictionProvider()


# ==========================================================
# PROVIDER INITIALIZATION
# ==========================================================

def test_provider_initialization(provider):

    assert isinstance(
        provider,
        OfflineSyntheticPredictionProvider,
    )


def test_initial_retrieval_count(provider):

    assert provider.retrieval_count == 0


def test_independent_provider_instances():

    first = OfflineSyntheticPredictionProvider()

    second = OfflineSyntheticPredictionProvider()

    first.get_prediction("food_recommendation")

    assert first.retrieval_count == 1

    assert second.retrieval_count == 0


# ==========================================================
# INDIVIDUAL PREDICTION TESTS
# ==========================================================

@pytest.mark.parametrize(
    "model_name",
    MODEL_NAMES,
)
def test_individual_prediction_retrieval(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    assert prediction["model"] == model_name

    assert prediction["status"] == "SUCCESS"


@pytest.mark.parametrize(
    "model_name",
    MODEL_NAMES,
)
def test_expected_feature_count(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    assert prediction["input_feature_count"] == (
        EXPECTED_FEATURE_COUNTS[model_name]
    )


@pytest.mark.parametrize(
    "model_name",
    MODEL_NAMES,
)
def test_expected_prediction_value(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    assert prediction["prediction"] == (
        EXPECTED_PREDICTIONS[model_name]
    )


@pytest.mark.parametrize(
    "model_name",
    MODEL_NAMES,
)
def test_individual_prediction_safety(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    verify_safety(prediction)


@pytest.mark.parametrize(
    "model_name",
    MODEL_NAMES,
)
def test_prediction_interpretation(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    assert isinstance(
        prediction["interpretation"],
        str,
    )

    assert prediction["interpretation"].strip()


# ==========================================================
# CLASSIFICATION PROBABILITY TESTS
# ==========================================================

@pytest.mark.parametrize(
    "model_name",
    [
        "food_recommendation",
        "health_trend",
    ],
)
def test_expected_class_probabilities(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    assert prediction["class_probabilities"] == (
        EXPECTED_PROBABILITIES[model_name]
    )


@pytest.mark.parametrize(
    "model_name",
    [
        "food_recommendation",
        "health_trend",
    ],
)
def test_probability_sum(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    probabilities = prediction[
        "class_probabilities"
    ]

    assert sum(
        probabilities.values()
    ) == pytest.approx(
        1.0,
        abs=1e-5,
    )


@pytest.mark.parametrize(
    "model_name",
    [
        "food_recommendation",
        "health_trend",
    ],
)
def test_probability_range(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    for value in prediction[
        "class_probabilities"
    ].values():

        assert 0.0 <= value <= 1.0


@pytest.mark.parametrize(
    "model_name",
    [
        "food_recommendation",
        "health_trend",
    ],
)
def test_predicted_class_exists(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    assert str(
        prediction["prediction"]
    ) in prediction["class_probabilities"]


# ==========================================================
# COMPLIANCE PREDICTION TESTS
# ==========================================================

def test_compliance_prediction_range(provider):

    prediction = as_dict(
        provider.get_prediction(
            "dietary_compliance"
        )
    )

    assert 0.0 <= prediction["prediction"] <= 1.0


def test_compliance_percentage(provider):

    prediction = as_dict(
        provider.get_prediction(
            "dietary_compliance"
        )
    )

    percentage = round(
        prediction["prediction"] * 100,
        2,
    )

    assert percentage == 73.51


def test_compliance_has_no_class_probabilities(
    provider,
):

    prediction = as_dict(
        provider.get_prediction(
            "dietary_compliance"
        )
    )

    assert "class_probabilities" not in prediction


# ==========================================================
# COMBINED PREDICTION TESTS
# ==========================================================

def test_combined_prediction(provider):

    combined = as_dict(
        provider.get_prediction("all")
    )

    assert combined["project"] == "NutriCare AI"

    for model_name in MODEL_NAMES:

        assert model_name in combined


def test_combined_prediction_safety(provider):

    combined = as_dict(
        provider.get_prediction("all")
    )

    verify_safety(combined)


def test_combined_feature_count(provider):

    combined = as_dict(
        provider.get_prediction("all")
    )

    total = sum(
        combined[model_name]["input_feature_count"]
        for model_name in MODEL_NAMES
    )

    assert total == 50


@pytest.mark.parametrize(
    "model_name",
    MODEL_NAMES,
)
def test_combined_matches_individual_prediction(
    provider,
    model_name,
):

    combined = as_dict(
        provider.get_prediction("all")
    )

    individual = as_dict(
        provider.get_prediction(model_name)
    )

    assert combined[model_name] == individual


@pytest.mark.parametrize(
    "model_name",
    MODEL_NAMES,
)
def test_combined_nested_safety(
    provider,
    model_name,
):

    combined = as_dict(
        provider.get_prediction("all")
    )

    verify_safety(
        combined[model_name]
    )


# ==========================================================
# RETRIEVAL COUNTER TESTS
# ==========================================================

@pytest.mark.parametrize(
    "model_name",
    ALL_TARGETS,
)
def test_single_retrieval_counter(
    provider,
    model_name,
):

    provider.get_prediction(model_name)

    assert provider.retrieval_count == 1


def test_multiple_retrieval_counter(provider):

    for model_name in ALL_TARGETS:

        provider.get_prediction(model_name)

    assert provider.retrieval_count == 4


def test_repeated_retrieval_counter(provider):

    for _ in range(5):

        provider.get_prediction(
            "food_recommendation"
        )

    assert provider.retrieval_count == 5


# ==========================================================
# INVALID MODEL REJECTION
# ==========================================================

@pytest.mark.parametrize(
    "model_name",
    [
        "",
        "unknown",
        "FOOD_RECOMMENDATION",
        "model1",
        None,
        123,
        True,
        [],
        {},
        "all ",
        "../food_recommendation",
        "clinical_prediction",
    ],
)
def test_invalid_model_rejection(
    provider,
    model_name,
):

    with pytest.raises(
        (ValueError, RuntimeError, TypeError)
    ):

        provider.get_prediction(model_name)

    assert provider.retrieval_count == 0


# ==========================================================
# DETERMINISTIC OUTPUT TESTS
# ==========================================================

@pytest.mark.parametrize(
    "model_name",
    ALL_TARGETS,
)
def test_deterministic_prediction(
    provider,
    model_name,
):

    first = as_dict(
        provider.get_prediction(model_name)
    )

    second = as_dict(
        provider.get_prediction(model_name)
    )

    assert first == second


@pytest.mark.parametrize(
    "model_name",
    ALL_TARGETS,
)
def test_cross_instance_consistency(
    model_name,
):

    first = OfflineSyntheticPredictionProvider()

    second = OfflineSyntheticPredictionProvider()

    assert as_dict(
        first.get_prediction(model_name)
    ) == as_dict(
        second.get_prediction(model_name)
    )


# ==========================================================
# FIXTURE MUTATION PROTECTION
# ==========================================================

@pytest.mark.parametrize(
    "model_name",
    MODEL_NAMES,
)
def test_individual_fixture_mutation_protection(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    original = deepcopy(prediction)

    prediction["prediction"] = -999

    prediction["clinical_use_allowed"] = True

    prediction["patient_consumption_allowed"] = True

    restored = as_dict(
        provider.get_prediction(model_name)
    )

    assert restored == original


@pytest.mark.parametrize(
    "model_name",
    [
        "food_recommendation",
        "health_trend",
    ],
)
def test_nested_probability_mutation_protection(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    original = deepcopy(prediction)

    prediction["class_probabilities"]["0"] = 999

    restored = as_dict(
        provider.get_prediction(model_name)
    )

    assert restored == original


@pytest.mark.parametrize(
    "model_name",
    MODEL_NAMES,
)
def test_combined_fixture_mutation_protection(
    provider,
    model_name,
):

    combined = as_dict(
        provider.get_prediction("all")
    )

    original = deepcopy(combined)

    combined[model_name]["prediction"] = -999

    combined[model_name][
        "clinical_use_allowed"
    ] = True

    restored = as_dict(
        provider.get_prediction("all")
    )

    assert restored == original


def test_combined_mutation_does_not_affect_individual(
    provider,
):

    original = deepcopy(
        as_dict(
            provider.get_prediction(
                "food_recommendation"
            )
        )
    )

    combined = as_dict(
        provider.get_prediction("all")
    )

    combined["food_recommendation"][
        "prediction"
    ] = 999

    restored = as_dict(
        provider.get_prediction(
            "food_recommendation"
        )
    )

    assert restored == original


# ==========================================================
# JSON SERIALIZATION TESTS
# ==========================================================

@pytest.mark.parametrize(
    "model_name",
    ALL_TARGETS,
)
def test_prediction_json_serialization(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    serialized = json.dumps(
        prediction,
        allow_nan=False,
        ensure_ascii=False,
    )

    restored = json.loads(serialized)

    assert restored == prediction


@pytest.mark.parametrize(
    "model_name",
    ALL_TARGETS,
)
def test_serialization_preserves_safety(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    restored = json.loads(
        json.dumps(
            prediction,
            allow_nan=False,
        )
    )

    verify_safety(restored)


# ==========================================================
# PATIENT DATA EXCLUSION
# ==========================================================

@pytest.mark.parametrize(
    "model_name",
    ALL_TARGETS,
)
def test_no_patient_identifiers(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    forbidden_fields = {
        "patient_id",
        "patient_name",
        "patient_profile",
        "email",
        "phone",
        "medical_record",
        "access_token",
        "api_key",
    }

    def verify_fields(value):

        if isinstance(value, dict):

            assert not (
                forbidden_fields & set(value)
            )

            for child in value.values():

                verify_fields(child)

        elif isinstance(value, list):

            for child in value:

                verify_fields(child)

    verify_fields(prediction)


# ==========================================================
# OFFLINE EXECUTION
# ==========================================================

@pytest.mark.parametrize(
    "model_name",
    ALL_TARGETS,
)
def test_offline_prediction_execution(
    provider,
    model_name,
):

    prediction = as_dict(
        provider.get_prediction(model_name)
    )

    verify_safety(prediction)

    assert provider.retrieval_count == 1
