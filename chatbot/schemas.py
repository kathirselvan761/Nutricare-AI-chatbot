
from pydantic import BaseModel, Field, field_validator
from typing import Literal


class ChatRequest(BaseModel):

    message: str = Field(
        ...,
        min_length=1,
        max_length=3000
    )

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Message cannot be empty")

        return value


class ChatResponse(BaseModel):

    success: bool

    chatbot_name: str

    message: str

    response: str

    model: str

    emergency: bool = False

    response_type: Literal[
        "medical_guidance",
        "emergency"
    ]

    disclaimer: str


class HealthResponse(BaseModel):

    status: str

    service: str

    model: str
