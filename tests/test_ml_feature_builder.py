
import json

import pytest

from chatbot.ml_feature_builder import (
    MLFeatureBuilder,
    MLFeatureBuilderError,
    SAMPLE_FEATURE_FILE
)


@pytest.fixture(scope="module")
def builder():
    return MLFeatureBuilder()


@pytest.fixture
def sample():

    with SAMPLE_FEATURE_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def test_load_sample_fixture(builder):

    result = builder.load_sample_features()

    assert result["synthetic_data"] is True

    assert len(result["food"]) == 28
    assert len(result["compliance"]) == 8
    assert len(result["health"]) == 14


@pytest.mark.parametrize(
    "model,key,count",
    [
        ("food_recommendation", "food", 28),
        ("dietary_compliance", "compliance", 8),
        ("health_trend", "health", 14)
    ]
)
def test_individual_payload(
    builder, sample, model, key, count
):

    result = builder.build_prediction_payload(
        model,
        sample[key],
        synthetic_data=True
    )

    assert set(result) == {
        "synthetic_data",
        "features"
    }

    assert result["synthetic_data"] is True
    assert len(result["features"]) == count
    assert result["features"] == sample[key]


def test_combined_payload(builder, sample):

    result = builder.build_all_features(
        sample["food"],
        sample["compliance"],
        sample["health"],
        synthetic_data=True
    )

    assert result == sample


def test_missing_feature_rejected(builder, sample):

    del sample["food"]["age"]

    with pytest.raises(MLFeatureBuilderError):

        builder.build_food_features(
            sample["food"],
            synthetic_data=True
        )


def test_invalid_numeric_rejected(builder, sample):

    sample["compliance"]["health_compliance_rate"] = 2

    with pytest.raises(MLFeatureBuilderError):

        builder.build_compliance_features(
            sample["compliance"],
            synthetic_data=True
        )


def test_invalid_category_rejected(builder, sample):

    sample["food"]["gender"] = "invalid"

    with pytest.raises(MLFeatureBuilderError):

        builder.build_food_features(
            sample["food"],
            synthetic_data=True
        )


@pytest.mark.parametrize(
    "flag",
    [False, None, 1, "true"]
)
def test_research_restriction(builder, sample, flag):

    with pytest.raises(MLFeatureBuilderError):

        builder.build_food_features(
            sample["food"],
            synthetic_data=flag
        )


def test_default_research_restriction(builder, sample):

    with pytest.raises(MLFeatureBuilderError):

        builder.build_food_features(
            sample["food"]
        )


def test_unknown_model(builder):

    with pytest.raises(MLFeatureBuilderError):

        builder.build_features(
            "unknown",
            {},
            synthetic_data=True
        )


def test_missing_fixture(builder, tmp_path):

    with pytest.raises(MLFeatureBuilderError):

        builder.load_sample_features(
            tmp_path / "missing.json"
        )


def test_invalid_fixture_json(builder, tmp_path):

    path = tmp_path / "invalid.json"

    path.write_text(
        "{invalid json",
        encoding="utf-8"
    )

    with pytest.raises(MLFeatureBuilderError):

        builder.load_sample_features(path)


def test_invalid_fixture_structure(builder, tmp_path):

    path = tmp_path / "invalid.json"

    path.write_text(
        '{"synthetic_data": true}',
        encoding="utf-8"
    )

    with pytest.raises(MLFeatureBuilderError):

        builder.load_sample_features(path)


def test_non_synthetic_fixture(
    builder, sample, tmp_path
):

    sample["synthetic_data"] = False

    path = tmp_path / "invalid.json"

    path.write_text(
        json.dumps(sample),
        encoding="utf-8"
    )

    with pytest.raises(MLFeatureBuilderError):

        builder.load_sample_features(path)


def test_json_serialization(builder, sample):

    serialized = builder.serialize_payload(sample)

    assert json.loads(serialized) == sample


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf")]
)
def test_non_finite_serialization(builder, value):

    with pytest.raises(MLFeatureBuilderError):

        builder.serialize_payload(
            {"value": value}
        )


def test_missing_history_preserved(builder, sample):

    result = builder.build_compliance_features(
        sample["compliance"],
        synthetic_data=True
    )

    assert result["previous_week_compliance"] is None

    assert result["compliance_rolling_3weeks"] is None

    assert result["compliance_std_4weeks"] is None


def test_input_not_modified(builder, sample):

    original = json.dumps(sample)

    builder.build_all_features(
        sample["food"],
        sample["compliance"],
        sample["health"],
        synthetic_data=True
    )

    assert json.dumps(sample) == original


def test_builder_safety_summary(builder):

    summary = builder.get_summary()

    assert summary["mode"] == "RESEARCH_ONLY"

    assert summary["clinical_use_allowed"] is False

    assert summary["patient_predictions_allowed"] is False

    assert summary["prediction_calls_performed"] is False

    assert summary[
        "automatic_patient_feature_generation"
    ] is False

    assert summary["unresolved_upstream_features"] == 8
