
from fastapi import FastAPI

from chatbot.routes import router
from chatbot.personalized_routes import (
    router as personalized_router
)

app = FastAPI(
    title="NutriCare AI Chatbot API",
    description=(
        "Medical education and nutrition "
        "guidance chatbot for NutriCare AI."
    ),
    version="1.0.0"
)


app.include_router(
    router,
    prefix="/api/v1/chatbot",
    tags=["NutriCare Chatbot"]
)

app.include_router(
    personalized_router,
    prefix="/api/v1/chatbot"
)

@app.get("/")
def root():

    return {
        "service": "NutriCare AI Chatbot",
        "status": "running",
        "version": "1.0.0",
        "documentation": "/docs"
    }
