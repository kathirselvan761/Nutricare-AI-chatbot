
from google import genai
from google.genai import types

from chatbot.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    MAX_MESSAGE_LENGTH,
    MAX_OUTPUT_TOKENS,
    TEMPERATURE
)

from chatbot.prompts import MEDICAL_SYSTEM_PROMPT


class GeminiService:

    def __init__(self):

        self.client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        self.model = GEMINI_MODEL

    def generate_response(self, message: str) -> str:

        message = message.strip()

        if not message:
            raise ValueError("Message cannot be empty")

        if len(message) > MAX_MESSAGE_LENGTH:
            raise ValueError("Message is too long")

        response = self.client.models.generate_content(
            model=self.model,
            contents=message,
            config=types.GenerateContentConfig(
                system_instruction=MEDICAL_SYSTEM_PROMPT,
                temperature=TEMPERATURE,
                max_output_tokens=MAX_OUTPUT_TOKENS
            )
        )

        if not response.text:
            raise RuntimeError(
                "No response received from Gemini"
            )

        return response.text
