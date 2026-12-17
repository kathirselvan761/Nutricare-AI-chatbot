
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

GEMINI_MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.1-flash-lite"
)

CHATBOT_NAME = "NutriCare AI Assistant"

MAX_MESSAGE_LENGTH = 3000
MAX_OUTPUT_TOKENS = 2048
TEMPERATURE = 0.3

if not GEMINI_API_KEY:
    raise ValueError(
        "GEMINI_API_KEY is missing in the .env file"
    )
