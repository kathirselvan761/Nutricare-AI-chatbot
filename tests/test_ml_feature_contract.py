
import pytest

from chatbot.ml_feature_contract import (
    FEATURE_CONTRACTS,
    FOOD_FEATURES,
    COMPLIANCE_FEATURES,
    HEALTH_FEATURES,
    FeatureContractError,
    get_expected_features,
    validate_feature_contract,
    validate_algorithm,
    verify_registry
)


# =====================================================
# 1. REGISTRY VERIFICATION
# =====================================================

def test_registry():

    assert verify_registry() is True


# =====================================================
# 2. FEATURE COUNT VERIFICATION
# =====================================================

@pytest.mark.parametrize(
    "model_name, expected_count",
    [
        ("food_recommendation", 28),
        ("dietary_compliance", 8),
        ("health_trend", 14)
    ]
)
def test_feature_counts(
    model_name,
    expected_count
):

    features = get_expected_features(model_name)

    assert len(features) == expected_count

    assert len(set(features)) == expected_count


def test_total_features():

    assert sum(
        len(features)
        for features in FEATURE_CONTRACTS.values()
    ) == 50


# =====================================================
# 3. VALID FEATURE CONTRACTS
# =====================================================

@pytest.mark.parametrize(
    "model_name, features",
    [
        ("food_recommendation", FOOD_FEATURES),
        ("dietary_compliance", COMPLIANCE_FEATURES),
        ("health_trend", HEALTH_FEATURES)
    ]
)
def test_valid_contract(model_name, features):

    assert validate_feature_contract(
        model_name,
        list(features)
    ) is True


# =====================================================
# 4. MISSING FEATURE
# =====================================================

def test_missing_feature():

    features = list(FOOD_FEATURES[:-1])

    with pytest.raises(FeatureContractError):

        validate_feature_contract(
            "food_recommendation",
            features
        )


# =====================================================
# 5. UNEXPECTED FEATURE
# =====================================================

def test_unexpected_feature():

    features = list(FOOD_FEATURES)

    features.append("unknown_feature")

    with pytest.raises(FeatureContractError):

        validate_feature_contract(
            "food_recommendation",
            features
        )


# =====================================================
# 6. INCORRECT FEATURE WITH SAME COUNT
# =====================================================

def test_wrong_feature_same_count():

    features = list(FOOD_FEATURES)

    features[0] = "incorrect_age"

    assert len(features) == 28

    with pytest.raises(FeatureContractError):

        validate_feature_contract(
            "food_recommendation",
            features
        )


# =====================================================
# 7. DUPLICATE FEATURE
# =====================================================

def test_duplicate_feature():

    features = list(FOOD_FEATURES)

    features[1] = features[0]

    with pytest.raises(FeatureContractError):

        validate_feature_contract(
            "food_recommendation",
            features
        )


# =====================================================
# 8. INCORRECT FEATURE ORDER
# =====================================================

def test_wrong_feature_order():

    features = list(FOOD_FEATURES)

    features[0], features[1] = (
        features[1],
        features[0]
    )

    with pytest.raises(
        FeatureContractError,
        match="Feature order mismatch"
    ):

        validate_feature_contract(
            "food_recommendation",
            features
        )


# =====================================================
# 9. UNKNOWN MODEL
# =====================================================

def test_unknown_model():

    with pytest.raises(FeatureContractError):

        get_expected_features("unknown_model")


# =====================================================
# 10. INVALID FEATURE TYPES
# =====================================================

@pytest.mark.parametrize(
    "invalid_features",
    [
        None,
        "age",
        [123],
        [""]
    ]
)
def test_invalid_feature_type(invalid_features):

    with pytest.raises(FeatureContractError):

        validate_feature_contract(
            "food_recommendation",
            invalid_features
        )


# =====================================================
# 11. VALID MODEL ALGORITHMS
# =====================================================

@pytest.mark.parametrize(
    "model_name, algorithm",
    [
        ("food_recommendation", "LightGBM"),
        ("dietary_compliance", "LightGBM"),
        ("health_trend", "XGBoost")
    ]
)
def test_valid_algorithm(model_name, algorithm):

    assert validate_algorithm(
        model_name,
        algorithm
    ) is True


# =====================================================
# 12. INCORRECT MODEL ALGORITHM
# =====================================================

def test_wrong_algorithm():

    with pytest.raises(FeatureContractError):

        validate_algorithm(
            "food_recommendation",
            "RandomForest"
        )


# =====================================================
# 13. HEALTH TREND CONTRACT PRESERVATION
# =====================================================

def test_health_trend_feature_preserved():

    # Preserve the existing deployed feature contract.
    # Potential target leakage remains unresolved.

    assert "health_trend" in HEALTH_FEATURES
