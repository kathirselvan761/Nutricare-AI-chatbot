
from fastapi import APIRouter, HTTPException

from chatbot.schemas import (
    ChatRequest,
    ChatResponse,
    HealthResponse
)

from chatbot.gemini_service import GeminiService

from chatbot.config import (
    CHATBOT_NAME,
    GEMINI_MODEL
)

from chatbot.safety import (
    detect_emergency,
    get_emergency_response
)


router = APIRouter()

gemini_service = GeminiService()


DISCLAIMER = (
    "This information is for educational purposes "
    "and does not replace professional medical advice."
)


@router.get(
    "/health",
    response_model=HealthResponse
)
def health_check():

    return HealthResponse(
        status="running",
        service=CHATBOT_NAME,
        model=GEMINI_MODEL
    )


@router.post(
    "/chat",
    response_model=ChatResponse
)
def chat(request: ChatRequest):

    message = request.message

    if detect_emergency(message):

        return ChatResponse(
            success=True,
            chatbot_name=CHATBOT_NAME,
            message=message,
            response=get_emergency_response(),
            model="rule-based-safety",
            emergency=True,
            response_type="emergency",
            disclaimer=DISCLAIMER
        )

    try:

        answer = gemini_service.generate_response(
            message
        )

        return ChatResponse(
            success=True,
            chatbot_name=CHATBOT_NAME,
            message=message,
            response=answer,
            model=GEMINI_MODEL,
            emergency=False,
            response_type="medical_guidance",
            disclaimer=DISCLAIMER
        )

    except Exception as error:

        status_code = getattr(error, "code", None)

        if status_code == 429:

            raise HTTPException(
                status_code=429,
                detail=(
                    "Chatbot usage limit reached. "
                    "Please try again later."
                )
            )

        if status_code in (401, 403, 404):

            raise HTTPException(
                status_code=503,
                detail="Chatbot service unavailable."
            )

        raise HTTPException(
            status_code=502,
            detail=(
                "Unable to generate a response. "
                "Please try again later."
            )
        )
