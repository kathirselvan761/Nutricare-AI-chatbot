
import json
import pytest

from pathlib import Path
from chatbot.patient_context import PatientProfile
from chatbot.context_builder import ContextBuilder


@pytest.fixture
def profile():

    base_dir = Path(__file__).resolve().parent.parent

    sample_file = (
        base_dir /
        "sample_data" /
        "sample_patient.json"
    )

    with open(sample_file, "r", encoding="utf-8") as file:
        data = json.load(file)

    return PatientProfile(**data)


# TEST 1 - Patient context
def test_patient_context(profile):

    context = json.loads(
        ContextBuilder.build_patient_context(profile)
    )

    assert context["age"] == 45


# TEST 2 - BMI context
def test_bmi_context(profile):

    context = json.loads(
        ContextBuilder.build_patient_context(profile)
    )

    assert context["bmi"] == 28.37


# TEST 3 - Allergy context
def test_allergy_context(profile):

    context = json.loads(
        ContextBuilder.build_patient_context(profile)
    )

    assert "peanuts" in context["food_allergies"]


# TEST 4 - Disease context
def test_condition_context(profile):

    context = json.loads(
        ContextBuilder.build_patient_context(profile)
    )

    assert "hypertension" in context["diagnosed_conditions"]


# TEST 5 - Complete chat context
def test_chat_context(profile):

    message = "Suggest suitable breakfast foods."

    context = json.loads(
        ContextBuilder.build_chat_context(
            message,
            profile
        )
    )

    assert context["patient_question"] == message

    assert context["context_type"] == (
        "synthetic_test_profile"
    )

    assert context["patient_profile"]["bmi"] == 28.37


# TEST 6 - Empty question
def test_empty_question(profile):

    with pytest.raises(ValueError):

        ContextBuilder.build_chat_context(
            "",
            profile
        )


# TEST 7 - Long question
def test_long_question(profile):

    with pytest.raises(ValueError):

        ContextBuilder.build_chat_context(
            "A" * 3001,
            profile
        )
