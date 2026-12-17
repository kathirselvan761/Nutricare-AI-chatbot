
import json

from pathlib import Path
from fastapi import APIRouter, HTTPException

from chatbot.config import (
    CHATBOT_NAME,
    GEMINI_MODEL
)

from chatbot.patient_context import PatientProfile

from chatbot.personalized_service import (
    PersonalizedChatbotService
)

from chatbot.personalized_schemas import (
    PersonalizedChatRequest,
    PersonalizedChatResponse
)

from chatbot.safety import (
    detect_emergency,
    get_emergency_response
)


# =========================================================
# ROUTER CONFIGURATION
# =========================================================

router = APIRouter(
    tags=["Personalized Chatbot"]
)

personalized_service = PersonalizedChatbotService()


# =========================================================
# FILE PATH CONFIGURATION
# =========================================================

BASE_DIR = Path(__file__).resolve().parent.parent

SAMPLE_PROFILE_PATH = (
    BASE_DIR /
    "sample_data" /
    "sample_patient.json"
)


# =========================================================
# MEDICAL DISCLAIMER
# =========================================================

DISCLAIMER = (
    "This is educational guidance using a synthetic "
    "patient profile. It is not a medical diagnosis "
    "or a substitute for professional medical advice."
)

EMERGENCY_DISCLAIMER = (
    "Emergency safety guidance. "
    "No patient profile or AI prediction was used. "
    "Seek immediate professional medical assistance."
)


# =========================================================
# LOAD SYNTHETIC PATIENT PROFILE
# =========================================================

def load_sample_profile() -> PatientProfile:

    try:

        with open(
            SAMPLE_PROFILE_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            data = json.load(file)

        return PatientProfile(**data)

    except (OSError, ValueError, TypeError):

        raise HTTPException(
            status_code=503,
            detail="Synthetic patient profile unavailable"
        )


# =========================================================
# PERSONALIZED CHATBOT API
# =========================================================

@router.post(
    "/personalized",
    response_model=PersonalizedChatResponse
)
def personalized_chat(
    request: PersonalizedChatRequest
):

    # =====================================================
    # STEP 1 - EMERGENCY SAFETY CHECK
    # Must execute BEFORE loading patient profile
    # =====================================================

    if detect_emergency(request.message):

        return PersonalizedChatResponse(
            success=True,
            chatbot_name=CHATBOT_NAME,
            message=request.message,
            response=get_emergency_response(),
            model="rule-based-safety",
            personalized=False,
            emergency=True,
            response_type="emergency",
            profile_source="synthetic_test_profile",
            disclaimer=EMERGENCY_DISCLAIMER
        )

    # =====================================================
    # STEP 2 - LOAD PATIENT PROFILE
    # Only for non-emergency requests
    # =====================================================

    profile = load_sample_profile()

    # =====================================================
    # STEP 3 - GENERATE PERSONALIZED RESPONSE
    # =====================================================

    try:

        result = personalized_service.generate_response(
            request.message,
            profile
        )

        emergency = result["emergency"]

        # =================================================
        # STEP 4 - RETURN STRUCTURED JSON RESPONSE
        # =================================================

        return PersonalizedChatResponse(
            success=result["success"],
            chatbot_name=CHATBOT_NAME,
            message=request.message,
            response=result["response"],
            model=(
                "rule-based-safety"
                if emergency
                else GEMINI_MODEL
            ),
            personalized=result["personalized"],
            emergency=emergency,
            response_type=(
                "emergency"
                if emergency
                else "personalized_guidance"
            ),
            profile_source="synthetic_test_profile",
            disclaimer=(
                EMERGENCY_DISCLAIMER
                if emergency
                else DISCLAIMER
            )
        )

    # =====================================================
    # STEP 5 - INPUT VALIDATION ERROR
    # =====================================================

    except ValueError:

        raise HTTPException(
            status_code=422,
            detail="Message or combined context exceeds limits"
        )

    # =====================================================
    # STEP 6 - GEMINI API ERROR HANDLING
    # =====================================================

    except Exception as error:

        status_code = getattr(error, "code", None)

        # API quota exceeded
        if status_code == 429:

            raise HTTPException(
                status_code=429,
                detail="API quota exceeded. Try again later."
            )

        # Authentication or model availability error
        if status_code in (401, 403, 404):

            raise HTTPException(
                status_code=503,
                detail="AI service temporarily unavailable"
            )

        # General AI service failure
        raise HTTPException(
            status_code=502,
            detail="Unable to generate chatbot response"
        )
