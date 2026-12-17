
from google import genai
from google.genai import types
from chatbot.config import GEMINI_API_KEY


MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash"
]


def main():

    print("=" * 65)
    print("NUTRICARE AI - MODEL AVAILABILITY TEST")
    print("=" * 65)

    client = genai.Client(
        api_key=GEMINI_API_KEY
    )

    working_model = None

    for model in MODELS:

        print("\nTesting model:", model)

        try:

            response = client.models.generate_content(
                model=model,
                contents="Reply with the single word SUCCESS.",
                config=types.GenerateContentConfig(
                    max_output_tokens=128
                )
            )

            if response.text:

                print("Status: PASS")
                print("Response:", response.text)

                working_model = model
                break

            else:
                print("Status: EMPTY RESPONSE")

        except Exception as error:

            print("Status: FAILED")
            print("Error type:", type(error).__name__)
            print(
                "Status code:",
                getattr(error, "code", "Unknown")
            )
            print(
                "Error message:",
                str(error).replace(
                    GEMINI_API_KEY, "[REDACTED]"
                )
            )

            if getattr(error, "code", None) in (401, 403, 429):
                print("Stopping due to access or quota error.")
                break

    print("\n" + "=" * 65)
    print("FINAL TEST RESULT")
    print("=" * 65)

    if working_model:
        print("Working model:", working_model)
        print("Gemini generation: SUCCESS")
        print("\nUpdate your .env file:")
        print(f"GEMINI_MODEL={working_model}")
    else:
        print("No working model verified.")
        print("Check the detailed errors above.")

    client.close()


if __name__ == "__main__":
    main()
