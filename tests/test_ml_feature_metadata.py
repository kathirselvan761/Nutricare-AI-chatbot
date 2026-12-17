
import pytest

from knowledge_base.ml_metadata import (
    REQUIRED_FILES,
    MLMetadataError,
    load_metadata_file
)

from chatbot.ml_feature_metadata import get_ml_metadata


@pytest.fixture(scope="module")
def metadata():
    return get_ml_metadata()


def test_all_reports_loaded(metadata):
    assert len(metadata.reports) == 13
    assert set(metadata.reports) == set(REQUIRED_FILES)


@pytest.mark.parametrize(
    "model,total,numeric,categorical",
    [
        ("food_recommendation", 28, 17, 11),
        ("dietary_compliance", 8, 8, 0),
        ("health_trend", 14, 13, 1)
    ]
)
def test_model_feature_counts(
    metadata, model, total, numeric, categorical
):
    assert len(metadata.get_feature_names(model)) == total

    assert len(
        metadata.get_numeric_features(model)
    ) == numeric

    assert len(
        metadata.get_categorical_features(model)
    ) == categorical


def test_food_class_mapping(metadata):
    assert metadata.get_class_mapping(
        "food_recommendation"
    ) == {
        0: "not_ordered",
        1: "ordered"
    }


def test_health_class_mapping(metadata):
    assert metadata.get_class_mapping(
        "health_trend"
    ) == {
        0: "declining",
        1: "improving",
        2: "stable"
    }


def test_compliance_range(metadata):
    assert metadata.get_compliance_output_range() == (
        0.0, 1.0
    )


def test_gender_categories(metadata):
    assert set(
        metadata.get_allowed_categories(
            "food_recommendation",
            "gender"
        )
    ) == {"male", "female", "other"}


def test_all_fitted_categories(metadata):

    for model in (
        "food_recommendation",
        "dietary_compliance",
        "health_trend"
    ):

        for feature in metadata.get_categorical_features(model):

            values = metadata.get_allowed_categories(
                model, feature
            )

            assert values
            assert len(values) == len(set(values))


def test_unknown_model(metadata):
    with pytest.raises(MLMetadataError):
        metadata.get_feature_names("unknown_model")


def test_unknown_report(metadata):
    with pytest.raises(MLMetadataError):
        metadata.get_report("unknown.json")


def test_unknown_category_feature(metadata):
    with pytest.raises(MLMetadataError):
        metadata.get_allowed_categories(
            "food_recommendation",
            "unknown_feature"
        )


def test_regression_has_no_class_mapping(metadata):
    with pytest.raises(MLMetadataError):
        metadata.get_class_mapping("dietary_compliance")


def test_missing_metadata_file(tmp_path):
    with pytest.raises(MLMetadataError):
        load_metadata_file(
            REQUIRED_FILES[0],
            tmp_path
        )


def test_invalid_json(tmp_path):

    filename = REQUIRED_FILES[0]

    (tmp_path / filename).write_text(
        "{invalid json",
        encoding="utf-8"
    )

    with pytest.raises(MLMetadataError):
        load_metadata_file(filename, tmp_path)


def test_unsafe_clinical_flag(tmp_path):

    filename = REQUIRED_FILES[0]

    (tmp_path / filename).write_text(
        '{"clinical_use_allowed": true}',
        encoding="utf-8"
    )

    with pytest.raises(MLMetadataError):
        load_metadata_file(filename, tmp_path)


def test_unresolved_features(metadata):

    assert len(
        metadata.get_unresolved_features()
    ) == 8

    assert len(
        metadata.get_unresolved_features(
            "health_trend"
        )
    ) == 7

    assert len(
        metadata.get_unresolved_features(
            "dietary_compliance"
        )
    ) == 1


def test_temporal_audit(metadata):

    audit = metadata.get_health_leakage_audit()

    assert audit["checks_passed"] == 103
    assert audit["checks_failed"] == 0
    assert audit["full_leakage_clearance"] is False


def test_research_safety(metadata):

    summary = metadata.get_summary()

    assert summary["mode"] == "RESEARCH_ONLY"
    assert summary["clinical_use_allowed"] is False
    assert summary["patient_predictions_allowed"] is False
    assert summary["prediction_calls_performed"] is False
    assert summary["all_upstream_formulas_verified"] is False


def test_metadata_verification(metadata):
    assert metadata.verify_metadata() is True
