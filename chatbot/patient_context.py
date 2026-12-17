
from typing import Literal
from pydantic import BaseModel, Field, ConfigDict


class PatientProfile(BaseModel):

    model_config = ConfigDict(extra="forbid")

    age: int = Field(ge=18, le=120)

    gender: Literal[
        "male",
        "female",
        "other",
        "prefer_not_to_say"
    ]

    height_cm: float = Field(ge=100, le=250)

    weight_kg: float = Field(ge=25, le=350)

    diagnosed_conditions: list[str] = Field(
        default_factory=list
    )

    food_preference: Literal[
        "vegetarian",
        "non_vegetarian",
        "vegan",
        "eggetarian"
    ]

    food_allergies: list[str] = Field(
        default_factory=list
    )

    dietary_restrictions: list[str] = Field(
        default_factory=list
    )

    activity_level: Literal[
        "sedentary",
        "lightly_active",
        "moderately_active",
        "very_active"
    ]

    current_treatment: list[str] = Field(
        default_factory=list
    )

    health_goal: Literal[
        "general_health",
        "lose_weight",
        "gain_muscle",
        "maintain",
        "manage_condition"
    ]

    season: Literal[
        "summer",
        "winter",
        "monsoon",
        "unknown"
    ] = "unknown"

    language: Literal[
        "english",
        "tamil",
        "tanglish"
    ] = "english"

    @property
    def bmi(self) -> float:

        height_m = self.height_cm / 100

        return round(
            self.weight_kg / (height_m ** 2),
            2
        )

    @property
    def bmi_category(self) -> str:

        bmi = self.weight_kg / (
            (self.height_cm / 100) ** 2
        )

        if bmi < 18.5:
            return "underweight"

        elif bmi < 25:
            return "normal_range"

        elif bmi < 30:
            return "overweight"

        return "obesity"
