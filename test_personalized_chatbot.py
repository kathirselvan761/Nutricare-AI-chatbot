
import json

from pathlib import Path
from chatbot.patient_context import PatientProfile

from chatbot.personalized_service import (
    PersonalizedChatbotService
)


def main():

    print("=" * 65)
    print("NUTRICARE AI - PERSONALIZED MEDICAL CHATBOT")
    print("=" * 65)

    base_dir = Path(__file__).resolve().parent

    sample_file = (
        base_dir /
        "sample_data" /
        "sample_patient.json"
    )

    with open(
        sample_file,
        "r",
        encoding="utf-8"
    ) as file:

        profile = PatientProfile(
            **json.load(file)
        )

    service = PersonalizedChatbotService()

    print("\nSYNTHETIC PATIENT PROFILE")
    print("-" * 65)

    print("Age:", profile.age)
    print("Gender:", profile.gender)
    print("Height:", profile.height_cm, "cm")
    print("Weight:", profile.weight_kg, "kg")
    print("BMI:", profile.bmi)
    print("BMI Category:", profile.bmi_category)
    print("Conditions:", profile.diagnosed_conditions)
    print("Food Preference:", profile.food_preference)
    print("Allergies:", profile.food_allergies)
    print("Restrictions:", profile.dietary_restrictions)
    print("Activity:", profile.activity_level)
    print("Season:", profile.season)

    print("-" * 65)
    print("Use synthetic test questions only.")
    print("Type 'exit' to stop.")
    print("=" * 65)

    while True:

        message = input("\nPatient: ").strip()

        if message.lower() == "exit":
            print("Chatbot stopped.")
            break

        if not message:
            print("Please enter a question.")
            continue

        try:

            print("\nGenerating response...")

            result = service.generate_response(
                message,
                profile
            )

            print("\nNutriCare AI:")
            print("-" * 65)
            print(result["response"])
            print("-" * 65)

            print(
                "Personalized:",
                result["personalized"]
            )

            print(
                "Emergency:",
                result["emergency"]
            )

        except Exception as error:

            print("Request failed.")
            print("Error type:", type(error).__name__)

            if isinstance(error, ValueError):
                print("Validation error:", str(error))

            print(
                "Status code:",
                getattr(error, "code", "Unknown")
            )


if __name__ == "__main__":
    main()
