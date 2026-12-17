
import pytest

from pydantic import ValidationError
from chatbot.patient_context import PatientProfile


@pytest.fixture
def patient_data():

    return {
        "age": 45,
        "gender": "male",
        "height_cm": 170,
        "weight_kg": 82,
        "diagnosed_conditions": [
            "type_2_diabetes",
            "hypertension"
        ],
        "food_preference": "vegetarian",
        "food_allergies": ["peanuts"],
        "activity_level": "lightly_active",
        "health_goal": "manage_condition",
        "season": "summer",
        "language": "english"
    }


def test_valid_patient(patient_data):

    profile = PatientProfile(**patient_data)

    assert profile.age == 45


def test_bmi_calculation(patient_data):

    profile = PatientProfile(**patient_data)

    assert profile.bmi == 28.37


def test_bmi_category(patient_data):

    profile = PatientProfile(**patient_data)

    assert profile.bmi_category == "overweight"


@pytest.mark.parametrize(
    "weight, expected",
    [
        (50, "underweight"),
        (65, "normal_range"),
        (82, "overweight"),
        (100, "obesity")
    ]
)
def test_bmi_categories(
    patient_data,
    weight,
    expected
):

    patient_data["weight_kg"] = weight

    profile = PatientProfile(**patient_data)

    assert profile.bmi_category == expected


@pytest.mark.parametrize(
    "field, value",
    [
        ("age", 10),
        ("height_cm", 0),
        ("weight_kg", -20),
        ("food_preference", "invalid"),
        ("activity_level", "invalid"),
        ("language", "invalid"),
        ("season", "invalid")
    ]
)
def test_invalid_patient_fields(
    patient_data,
    field,
    value
):

    patient_data[field] = value

    with pytest.raises(ValidationError):

        PatientProfile(**patient_data)


def test_food_allergies(patient_data):

    profile = PatientProfile(**patient_data)

    assert "peanuts" in profile.food_allergies


def test_diagnosed_conditions(patient_data):

    profile = PatientProfile(**patient_data)

    assert "type_2_diabetes" in (
        profile.diagnosed_conditions
    )
