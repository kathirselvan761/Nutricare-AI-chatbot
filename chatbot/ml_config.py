
import os

from pathlib import Path
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")


# ML server configuration
ML_API_BASE_URL = os.getenv(
    "ML_API_BASE_URL", ""
).strip().rstrip("/")

ML_API_TIMEOUT = float(
    os.getenv("ML_API_TIMEOUT", "60")
)

ML_RESEARCH_API_KEY = os.getenv(
    "ML_RESEARCH_API_KEY", ""
).strip()

ML_RESEARCH_ENABLED = (
    os.getenv(
        "ML_RESEARCH_ENABLED", "false"
    ).lower() == "true"
)


# Model configuration
ML_MODELS = {
    "food_recommendation": {
        "endpoint": "/predict/food",
        "feature_count": 28,
        "task": "classification",
        "classes": [0, 1]
    },

    "dietary_compliance": {
        "endpoint": "/predict/compliance",
        "feature_count": 8,
        "task": "regression"
    },

    "health_trend": {
        "endpoint": "/predict/health",
        "feature_count": 14,
        "task": "classification",
        "classes": [0, 1, 2]
    }
}


# Safety restrictions
ML_CLINICAL_USE_ALLOWED = False
ML_PATIENT_PREDICTIONS_ALLOWED = False
ML_SYNTHETIC_DATA_ONLY = True
