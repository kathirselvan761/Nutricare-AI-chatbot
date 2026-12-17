
from chatbot.gemini_service import GeminiService
from chatbot.config import GEMINI_MODEL


def main():

    print("=" * 65)
    print("NUTRICARE AI - MEDICAL CHATBOT")
    print("=" * 65)

    print(f"AI Model: {GEMINI_MODEL}")
    print("Chatbot initialized")
    print("Type 'exit' to stop the chatbot")
    print("Use synthetic test questions only.")
    print("=" * 65)

    chatbot = GeminiService()

    while True:

        try:

            question = input("\nPatient: ").strip()

            if question.lower() in [
                "exit",
                "quit",
                "bye"
            ]:
                print("\nNutriCare AI: Goodbye!")
                break

            if not question:
                print("Please enter a question.")
                continue

            print("\nGenerating response...")

            answer = chatbot.generate_response(
                question
            )

            print("\nNutriCare AI:")
            print("-" * 65)
            print(answer)
            print("-" * 65)

        except KeyboardInterrupt:

            print("\nChatbot stopped.")
            break

        except Exception as error:

            print("\nRequest failed.")
            print("Error type:", type(error).__name__)
            print(
                "Status code:",
                getattr(error, "code", "Unknown")
            )


if __name__ == "__main__":
    main()
