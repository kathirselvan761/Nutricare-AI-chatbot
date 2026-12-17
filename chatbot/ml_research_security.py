
"""
NutriCare AI - Offline Research Security Gateway.

Responsibilities:
- Enforce disabled-by-default research access.
- Validate developer access credentials.
- Reject unauthorized requests before service execution.
- Preserve research-only safety restrictions.

No Gemini API calls.
No live ML prediction requests.
"""

import secrets

from chatbot.ml_research_config import (
    ResearchAccessConfig,
    validate_access_token,
)

from chatbot.ml_research_service import (
    MLResearchService,
)

from chatbot.ml_research_provider import (
    OfflineSyntheticPredictionProvider,
)

from chatbot.ml_research_router import (
    MLResearchQuestionRouter,
)

from chatbot.ml_research_schemas import (
    ResearchChatResponse,
    UnsupportedResearchResponse,
    ResearchResponse,
)


# ==========================================================
# SECURITY EXCEPTIONS
# ==========================================================

class MLResearchSecurityError(RuntimeError):

    """Research security failure."""


class ResearchAccessDisabledError(
    MLResearchSecurityError
):

    """Research access is disabled."""


class ResearchAuthenticationError(
    MLResearchSecurityError
):

    """Invalid or missing developer credentials."""


# ==========================================================
# RESEARCH ACCESS CONTROL
# ==========================================================

class ResearchAccessControl:

    def __init__(
        self,
        config: ResearchAccessConfig | None = None,
    ):

        self._config = (
            config
            if config is not None
            else ResearchAccessConfig.from_environment()
        )

        if not isinstance(
            self._config,
            ResearchAccessConfig,
        ):

            raise MLResearchSecurityError(
                "Invalid research access configuration."
            )

    def authorize(self, access_token):

        if self._config.enabled is not True:

            raise ResearchAccessDisabledError(
                "Research access is disabled."
            )

        if not validate_access_token(access_token):

            raise ResearchAuthenticationError(
                "Research authentication failed."
            )

        if not secrets.compare_digest(
            access_token,
            self._config.access_token,
        ):

            raise ResearchAuthenticationError(
                "Research authentication failed."
            )

        return True

    def get_summary(self):

        return self._config.get_summary()


# ==========================================================
# SECURED RESEARCH GATEWAY
# ==========================================================

class SecureMLResearchGateway:

    def __init__(
        self,
        config: ResearchAccessConfig | None = None,
    ):

        self._access_control = ResearchAccessControl(
            config=config,
        )

        self._provider = None

        self._service = None

    def _initialize_service(self):

        if self._service is None:

            provider = (
                OfflineSyntheticPredictionProvider()
            )

            router = MLResearchQuestionRouter()

            service = MLResearchService(
                provider=provider,
                router=router,
            )

            self._provider = provider

            self._service = service

        return self._service

    @staticmethod
    def verify_response_safety(response):

        if not isinstance(
            response,
            (
                ResearchChatResponse,
                UnsupportedResearchResponse,
            ),
        ):

            raise MLResearchSecurityError(
                "Invalid research response."
            )

        try:

            validated = type(response).model_validate_json(
                response.model_dump_json()
            )

        except ValueError as exc:

            raise MLResearchSecurityError(
                "Research response validation failed."
            ) from exc

        safety = validated.safety

        if safety.mode != "RESEARCH_ONLY":

            raise MLResearchSecurityError(
                "Invalid research response mode."
            )

        if safety.audience != "developer_research_only":

            raise MLResearchSecurityError(
                "Invalid research response audience."
            )

        if safety.synthetic_data is not True:

            raise MLResearchSecurityError(
                "Synthetic research confirmation missing."
            )

        disabled_flags = (
            "clinical_use_allowed",
            "patient_consumption_allowed",
            "feature_attribution_available",
            "full_leakage_clearance",
            "probability_calibration_verified",
            "patient_data_used",
            "gemini_used",
            "live_prediction_api_used",
        )

        for flag in disabled_flags:

            if getattr(safety, flag) is not False:

                raise MLResearchSecurityError(
                    "Unsafe research response rejected."
                )

        return validated

    def chat(
        self,
        request,
        *,
        access_token=None,
    ) -> ResearchResponse:

        # Authentication must happen first.

        self._access_control.authorize(
            access_token
        )

        # Validate request before service initialization.

        validated_request = (
            MLResearchService.validate_request(
                request
            )
        )

        MLResearchService.verify_research_permission(
            validated_request
        )

        service = self._initialize_service()

        response = service.chat(
            validated_request
        )

        return self.verify_response_safety(
            response
        )

    @property
    def retrieval_count(self):

        if self._provider is None:

            return 0

        return self._provider.retrieval_count

    def get_summary(self):

        return {
            **self._access_control.get_summary(),
            "service_initialized": (
                self._service is not None
            ),
            "retrieval_count": self.retrieval_count,
            "authentication_required": True,
            "prediction_source": (
                "offline_synthetic_fixture"
            ),
            "patient_data_used": False,
        }


# ==========================================================
# STANDALONE SECURITY VERIFICATION
# ==========================================================

def main():

    import json
    import socket

    from unittest.mock import patch

    from chatbot.ml_research_config import (
        MLResearchConfigError,
    )

    from chatbot.ml_research_service import (
        MLResearchServiceError,
    )

    print("=" * 70)
    print("NUTRICARE AI - RESEARCH ACCESS AND SAFETY")
    print("=" * 70)

    # Temporary in-memory test credential.
    # Never printed or saved to a file.

    test_token = secrets.token_hex(32)

    request = {
        "question": "Explain all models",
        "synthetic_data": True,
    }

    # ======================================================
    # DEFAULT DISABLED ACCESS
    # ======================================================

    disabled_gateway = SecureMLResearchGateway(
        config=ResearchAccessConfig()
    )

    try:

        disabled_gateway.chat(
            request,
            access_token=test_token,
        )

    except ResearchAccessDisabledError:

        print("Default disabled access: PASS")

    else:

        raise AssertionError(
            "Disabled research access was allowed."
        )

    assert disabled_gateway.retrieval_count == 0

    assert (
        disabled_gateway.get_summary()[
            "service_initialized"
        ]
        is False
    )

    print("Disabled service initialization bypass: PASS")

    # ======================================================
    # INVALID CONFIGURATION
    # ======================================================

    invalid_configs = [
        {"enabled": True},
        {"enabled": True, "access_token": "short"},
        {"enabled": 1, "access_token": test_token},
        {"enabled": "true", "access_token": test_token},
        {"enabled": True, "access_token": None},
        {"enabled": True, "access_token": " " * 64},
        {"enabled": True, "access_token": "a" * 257},
        {"enabled": True, "access_token": "é" * 64},
    ]

    rejected = 0

    for payload in invalid_configs:

        try:

            ResearchAccessConfig(**payload)

        except MLResearchConfigError:

            rejected += 1

        else:

            raise AssertionError(
                "Invalid configuration accepted."
            )

    print(
        "Invalid configuration rejection:",
        f"{rejected}/{len(invalid_configs)} PASS",
    )

    # ======================================================
    # ENABLED IN-MEMORY TEST CONFIGURATION
    # ======================================================

    config = ResearchAccessConfig(
        enabled=True,
        access_token=test_token,
    )

    gateway = SecureMLResearchGateway(
        config=config,
    )

    print("Secure gateway initialization: PASS")

    # ======================================================
    # INVALID CREDENTIAL REJECTION
    # ======================================================

    wrong_token = (
        ("0" if test_token[0] != "0" else "1")
        + test_token[1:]
    )

    invalid_tokens = [
        None,
        "",
        "short",
        wrong_token,
        test_token + " ",
        123,
        True,
        [],
        {},
        "é" * 64,
    ]

    rejected = 0

    for token in invalid_tokens:

        try:

            gateway.chat(
                request,
                access_token=token,
            )

        except ResearchAuthenticationError:

            rejected += 1

        else:

            raise AssertionError(
                "Invalid credentials accepted."
            )

    assert gateway.retrieval_count == 0

    assert (
        gateway.get_summary()[
            "service_initialized"
        ]
        is False
    )

    print(
        "Invalid credential rejection:",
        f"{rejected}/{len(invalid_tokens)} PASS",
    )

    print("Unauthorized service bypass: PASS")

    # ======================================================
    # AUTHENTICATION BEFORE REQUEST VALIDATION
    # ======================================================

    try:

        gateway.chat(
            None,
            access_token=wrong_token,
        )

    except ResearchAuthenticationError:

        print("Authentication before validation: PASS")

    else:

        raise AssertionError(
            "Authentication order is incorrect."
        )

    # ======================================================
    # UNSAFE REQUEST REJECTION
    # ======================================================

    unsafe_requests = [
        {
            "question": "Explain all models",
            "synthetic_data": False,
        },
        {
            "question": "Explain all models",
            "synthetic_data": True,
            "patient_facing": True,
        },
        {
            "question": "Explain all models",
        },
        {
            "question": "Explain all models",
            "synthetic_data": True,
            "patient_id": "not_allowed",
        },
        None,
    ]

    rejected = 0

    for payload in unsafe_requests:

        try:

            gateway.chat(
                payload,
                access_token=test_token,
            )

        except MLResearchServiceError:

            rejected += 1

        else:

            raise AssertionError(
                "Unsafe research request accepted."
            )

    assert gateway.retrieval_count == 0

    assert (
        gateway.get_summary()[
            "service_initialized"
        ]
        is False
    )

    print(
        "Unsafe request rejection:",
        f"{rejected}/{len(unsafe_requests)} PASS",
    )

    print("Unsafe request service bypass: PASS")

    # ======================================================
    # AUTHORIZED OFFLINE EXECUTION
    # ======================================================

    def reject_network(*args, **kwargs):

        raise RuntimeError(
            "Network access is prohibited."
        )

    with (
        patch.object(
            socket.socket,
            "connect",
            reject_network,
        ),
        patch.object(
            socket.socket,
            "connect_ex",
            reject_network,
        ),
        patch.object(
            socket,
            "create_connection",
            reject_network,
        ),
    ):

        response = gateway.chat(
            request,
            access_token=test_token,
        )

        assert response.success is True

        assert response.model_name == "all"

        assert response.explanation.total_models == 3

        assert (
            response.explanation.total_input_features
            == 50
        )

        assert gateway.retrieval_count == 1

        print("Authorized research access: PASS")

        print("Combined explanation: PASS")

        print("Offline execution: PASS")

        # Unsupported questions must not retrieve fixtures.

        unsupported = gateway.chat(
            {
                "question": "Diagnose my disease",
                "synthetic_data": True,
                "model_name": "all",
            },
            access_token=test_token,
        )

        assert unsupported.success is False

        assert gateway.retrieval_count == 1

        print("Unsupported prediction bypass: PASS")

    # ======================================================
    # RESPONSE SAFETY
    # ======================================================

    assert response.safety.mode == "RESEARCH_ONLY"

    assert (
        response.safety.clinical_use_allowed
        is False
    )

    assert (
        response.safety.patient_consumption_allowed
        is False
    )

    assert response.safety.gemini_used is False

    assert (
        response.safety.live_prediction_api_used
        is False
    )

    print("Research response safety: PASS")

    # ======================================================
    # UNSAFE RESPONSE REJECTION
    # ======================================================

    unsafe_safety = response.safety.model_copy(
        update={
            "clinical_use_allowed": True,
        }
    )

    unsafe_response = response.model_copy(
        update={
            "safety": unsafe_safety,
        }
    )

    try:

        gateway.verify_response_safety(
            unsafe_response
        )

    except MLResearchSecurityError:

        print("Unsafe response rejection: PASS")

    else:

        raise AssertionError(
            "Unsafe research response accepted."
        )

    # ======================================================
    # SECRET EXCLUSION
    # ======================================================

    summary = gateway.get_summary()

    assert test_token not in repr(config)

    assert test_token not in json.dumps(summary)

    assert test_token not in response.model_dump_json()

    print("Secret exclusion: PASS")

    # ======================================================
    # FINAL SUMMARY
    # ======================================================

    print("\n" + "=" * 70)
    print("RESEARCH SECURITY SUMMARY")
    print("=" * 70)

    print("Default access: DISABLED")

    print("Developer authentication: REQUIRED")

    print("Unauthorized prediction retrievals: 0")

    print(
        "Authorized fixture retrievals:",
        gateway.retrieval_count,
    )

    print("Mode: RESEARCH_ONLY")

    print("Clinical use allowed: False")

    print("Patient consumption allowed: False")

    print("Patient data used: NO")

    print("Gemini API calls: 0")

    print("Live ML API calls: 0")

    print("Persistent configuration changed: NO")

    print("\nOverall verification: PASS")

    print("Security status: READY_FOR_OFFLINE_TESTING")

    print("=" * 70)


if __name__ == "__main__":

    main()
