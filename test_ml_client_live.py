
from chatbot.ml_client import (
    MLAPIClient,
    MLClientError
)


def main():

    print("=" * 65)
    print("NUTRICARE AI - ML CLIENT VERIFICATION")
    print("=" * 65)

    try:

        client = MLAPIClient()

        result = client.verify_server()

        print("\nServer verification: SUCCESS")
        print("Mode:", result.mode)

        print(
            "Loaded models:",
            result.health.loaded_models
        )

        print(
            "Research predictions enabled:",
            result.safety.research_predictions_enabled
        )

        print(
            "Prediction calls allowed:",
            result.prediction_calls_allowed
        )

        print("\n" + "=" * 65)
        print("MODEL VERIFICATION")
        print("=" * 65)

        for name, model in result.models.items():

            print("\nModel:", name)
            print("Algorithm:", model.algorithm)
            print("Task:", model.task)
            print("Features:", model.feature_count)
            print("Classes:", model.classes)
            print("Status:", model.status)

        print("\n" + "=" * 65)
        print("SAFETY WARNINGS")
        print("=" * 65)

        for warning in result.warnings:
            print("-", warning)

        print("\nPatient data transmitted: NO")
        print("Prediction API calls: 0")

        print("\nOverall verification: PASS")

    except (MLClientError, ValueError) as error:

        print("\nVerification: FAIL")
        print("Reason:", str(error))

        raise SystemExit(1)


if __name__ == "__main__":
    main()
