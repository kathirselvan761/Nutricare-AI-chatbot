
import json
import httpx

from urllib.parse import urlsplit

from chatbot.ml_config import (
    ML_API_BASE_URL,
    ML_API_TIMEOUT,
    ML_MODELS
)


def main():

    print("=" * 65)
    print("NUTRICARE AI - ML SERVER CONNECTION TEST")
    print("=" * 65)

    if not ML_API_BASE_URL:
        print("ERROR: ML_API_BASE_URL is missing.")
        return

    url = urlsplit(ML_API_BASE_URL)

    if url.scheme != "https" or not url.hostname:
        print("ERROR: Valid HTTPS ML server URL required.")
        return

    print("ML Server:", ML_API_BASE_URL)
    print("Timeout:", ML_API_TIMEOUT)
    print("Mode: READ-ONLY VERIFICATION")

    endpoints = [
        "/",
        "/health",
        "/models",
        "/safety",
        "/models/food_recommendation",
        "/models/dietary_compliance",
        "/models/health_trend"
    ]

    passed = 0
    failed = 0

    with httpx.Client(
        timeout=ML_API_TIMEOUT,
        follow_redirects=False
    ) as client:

        for endpoint in endpoints:

            print("\n" + "=" * 65)
            print("GET", endpoint)
            print("=" * 65)

            try:

                response = client.get(
                    ML_API_BASE_URL + endpoint
                )

                print(
                    "HTTP Status:",
                    response.status_code
                )

                response.raise_for_status()

                data = response.json()

                if not isinstance(data, dict):
                    raise ValueError(
                        "Expected JSON object"
                    )

                print(
                    json.dumps(
                        data,
                        indent=4,
                        ensure_ascii=False
                    )
                )

                # Verify safety restrictions
                if data.get(
                    "clinical_use_allowed"
                ) is not False:
                    raise ValueError(
                        "Clinical safety flag missing or invalid"
                    )

                if endpoint == "/health":

                    if data.get("status") != "healthy":
                        raise ValueError(
                            "ML server is unhealthy"
                        )

                    if data.get("loaded_models") != 3:
                        raise ValueError(
                            "Not all models are loaded"
                        )

                if endpoint == "/safety":

                    if data.get(
                        "patient_predictions_enabled"
                    ) is not False:
                        raise ValueError(
                            "Patient predictions must be disabled"
                        )

                    if data.get(
                        "patient_consumption_allowed"
                    ) is not False:
                        raise ValueError(
                            "Patient consumption must be disabled"
                        )

                if endpoint.startswith("/models/"):

                    model_name = endpoint.split("/")[-1]

                    expected = ML_MODELS[
                        model_name
                    ]["feature_count"]

                    features = data.get(
                        "input_features", []
                    )

                    if (
                        data.get("model_name") != model_name
                        or data.get("status") != "LOADED"
                        or data.get("feature_count") != expected
                        or len(features) != expected
                        or len(set(features)) != expected
                    ):
                        raise ValueError(
                            "Model feature verification failed"
                        )

                    print(
                        "Feature verification: PASS"
                    )

                passed += 1
                print("Verification: PASS")

            except Exception as error:

                failed += 1

                print("Verification: FAIL")
                print(
                    "Error type:",
                    type(error).__name__
                )

                if isinstance(error, ValueError):
                    print("Reason:", str(error))

    print("\n" + "=" * 65)
    print("ML CONNECTION TEST SUMMARY")
    print("=" * 65)

    print("Total endpoints:", len(endpoints))
    print("Passed:", passed)
    print("Failed:", failed)

    print(
        "Overall status:",
        "PASS" if failed == 0 else "FAIL"
    )

    print("Prediction API calls: 0")
    print("Patient data transmitted: NO")


if __name__ == "__main__":
    main()
