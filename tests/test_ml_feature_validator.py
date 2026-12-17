
import json
from pathlib import Path

import pytest

from chatbot.ml_feature_validator import (
    MLFeatureValidator,
    MLFeatureValidationError
)


BASE_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def validator():
    return MLFeatureValidator()


@pytest.fixture
def sample():

    path = BASE_DIR / "sample_data" / "sample_ml_features.json"

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


@pytest.mark.parametrize(
    "model,key,count",
    [
        ("food_recommendation", "food", 28),
        ("dietary_compliance", "compliance", 8),
        ("health_trend", "health", 14)
    ]
)
def test_valid_model_features(
    validator, sample, model, key, count
):

    result = validator.validate_features(
        model,
        sample[key],
        synthetic_data=True
    )

    assert len(result) == count

    assert list(result) == (
        validator.metadata.get_feature_names(model)
    )


@pytest.mark.parametrize(
    "value",
    [False, None, 1, "true", "yes"]
)
def test_non_synthetic_rejected(validator, value):

    with pytest.raises(MLFeatureValidationError):
        validator.validate_research_mode(value)


@pytest.mark.parametrize(
    "feature,value",
    [
        ("age", -1),
        ("age", 0),
        ("age", None),
        ("age", True),
        ("age", "45"),
        ("age", float("nan")),
        ("age", float("inf")),
        ("calculated_bmi", 0),
        ("current_bmi", -1),
        ("has_hypertension", 2),
        ("has_type2_diabetes", -1),
        ("recorded_condition_count", 12),
        ("condition_status_unknown", 2),
        ("hour_sin", 1.1),
        ("hour_cos", -1.1),
        ("health_compliance_rate", 1.1),
        ("compliance_rate", -0.1),
        ("weekly_compliance_change", 1.1),
        ("compliance_std_4weeks", -0.1),
        ("month", 13),
        ("month", 1.5),
        ("week_of_year", 54),
        ("quarter", 5)
    ]
)
def test_invalid_numeric(validator, feature, value):

    with pytest.raises(MLFeatureValidationError):
        validator.validate_numeric(feature, value)


@pytest.mark.parametrize(
    "feature,value",
    [
        ("age", 45),
        ("calculated_bmi", 28.37),
        ("hour_sin", -1),
        ("hour_cos", 1),
        ("health_compliance_rate", 0),
        ("health_compliance_rate", 1),
        ("has_hypertension", 1),
        ("has_hypertension", None),
        ("previous_week_compliance", None),
        ("previous_quarter_bmi", None),
        ("month", 12),
        ("week_of_year", 53),
        ("quarter", 4)
    ]
)
def test_valid_numeric(validator, feature, value):

    assert validator.validate_numeric(
        feature, value
    ) == value


@pytest.mark.parametrize(
    "value",
    ["unknown_gender", "MALE", " male ", None, 1]
)
def test_invalid_category(validator, value):

    with pytest.raises(MLFeatureValidationError):

        validator.validate_categorical(
            "food_recommendation",
            "gender",
            value
        )


def test_missing_feature(validator, sample):

    del sample["food"]["age"]

    with pytest.raises(
        MLFeatureValidationError,
        match="Missing features"
    ):

        validator.validate_food_features(
            sample["food"],
            synthetic_data=True
        )


def test_unexpected_feature(validator, sample):

    sample["food"]["unknown_feature"] = 10

    with pytest.raises(
        MLFeatureValidationError,
        match="Unexpected features"
    ):

        validator.validate_food_features(
            sample["food"],
            synthetic_data=True
        )


def test_feature_order_restored(validator, sample):

    reversed_features = dict(
        reversed(list(sample["food"].items()))
    )

    result = validator.validate_food_features(
        reversed_features,
        synthetic_data=True
    )

    assert list(result) == (
        validator.metadata.get_feature_names(
            "food_recommendation"
        )
    )


def test_combined_validation(validator, sample):

    result = validator.validate_all_features(
        sample["food"],
        sample["compliance"],
        sample["health"],
        synthetic_data=True
    )

    assert result == sample


def test_invalid_feature_container(validator):

    with pytest.raises(MLFeatureValidationError):

        validator.validate_food_features(
            [],
            synthetic_data=True
        )
