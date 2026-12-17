
import json

from chatbot.patient_context import PatientProfile


class ContextBuilder:

    @staticmethod
    def build_patient_context(
        profile: PatientProfile
    ) -> str:

        context = {
            "age": profile.age,
            "gender": profile.gender,
            "height_cm": profile.height_cm,
            "weight_kg": profile.weight_kg,
            "bmi": profile.bmi,
            "bmi_category": profile.bmi_category,
            "diagnosed_conditions":
                profile.diagnosed_conditions,
            "food_preference":
                profile.food_preference,
            "food_allergies":
                profile.food_allergies,
            "dietary_restrictions":
                profile.dietary_restrictions,
            "activity_level":
                profile.activity_level,
            "current_treatment":
                profile.current_treatment,
            "health_goal":
                profile.health_goal,
            "season":
                profile.season,
            "language":
                profile.language
        }

        return json.dumps(
            context,
            ensure_ascii=False,
            indent=2
        )

    @staticmethod
    def build_chat_context(
        message: str,
        profile: PatientProfile
    ) -> str:

        message = message.strip()

        if not message:
            raise ValueError(
                "Message cannot be empty"
            )

        if len(message) > 3000:
            raise ValueError(
                "Message is too long"
            )

        context = {
            "context_type": "synthetic_test_profile",
            "patient_profile": json.loads(
                ContextBuilder.build_patient_context(
                    profile
                )
            ),
            "patient_question": message
        }

        return json.dumps(
            context,
            ensure_ascii=False,
            indent=2
        )
