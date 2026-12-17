
from google import genai
from chatbot.config import GEMINI_API_KEY


def test_gemini_connection():

    print("=" * 60)
    print("NUTRICARE AI - GEMINI API VERIFICATION")
    print("=" * 60)

    try:
        client = genai.Client(
            api_key=GEMINI_API_KEY
        )

        print("\nAPI key loaded: SUCCESS")

        print("\nFetching available Gemini models...")

        models = list(client.models.list())

        print("Gemini API connection: SUCCESS")

        print("\nAVAILABLE TEXT GENERATION MODELS")
        print("-" * 60)

        count = 0

        for model in models:

            actions = model.supported_actions or []

            if "generateContent" in actions:
                count += 1
                print(f"{count}. {model.name}")

        print("-" * 60)
        print(f"Total generation models: {count}")

        print("\nAPI VERIFICATION COMPLETED")

    except Exception as error:

        print("\nAPI connection: FAILED")
        print("Error type:", type(error).__name__)
        print("Status code:", getattr(error, "code", "Unknown"))
        raise SystemExit(1)


if __name__ == "__main__":
    test_gemini_connection()
