
from typing import Literal
from pydantic import BaseModel, Field, field_validator

from chatbot.config import MAX_MESSAGE_LENGTH


class PersonalizedChatRequest(BaseModel):

    message: str = Field(
        min_length=1,
        max_length=MAX_MESSAGE_LENGTH
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Message cannot be empty")

        return value


class PersonalizedChatResponse(BaseModel):

    success: bool

    chatbot_name: str

    message: str

    response: str

    model: str

    personalized: bool

    emergency: bool

    response_type: Literal[
        "personalized_guidance",
        "emergency"
    ]

    profile_source: Literal[
        "synthetic_test_profile"
    ]

    disclaimer: str
