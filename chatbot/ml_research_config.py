
"""
NutriCare AI - Offline Research Access Configuration.

Research access is disabled by default.
Separate from the live ML prediction API configuration.
"""

import os

from pathlib import Path
from dataclasses import dataclass, field

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(
    BASE_DIR / ".env",
    override=False,
)


RESEARCH_MODE = "RESEARCH_ONLY"

CLINICAL_USE_ALLOWED = False

PATIENT_CONSUMPTION_ALLOWED = False

MIN_ACCESS_TOKEN_LENGTH = 32

MAX_ACCESS_TOKEN_LENGTH = 256


class MLResearchConfigError(RuntimeError):

    """Invalid research access configuration."""


def validate_access_token(token):

    if not isinstance(token, str):

        return False

    if not (
        MIN_ACCESS_TOKEN_LENGTH
        <= len(token)
        <= MAX_ACCESS_TOKEN_LENGTH
    ):

        return False

    if not token.isascii():

        return False

    if any(
        not 33 <= ord(character) <= 126
        for character in token
    ):

        return False

    return True


@dataclass(frozen=True, slots=True)
class ResearchAccessConfig:

    enabled: bool = False

    access_token: str = field(
        default="",
        repr=False,
    )

    def __post_init__(self):

        if type(self.enabled) is not bool:

            raise MLResearchConfigError(
                "Research enabled must be a boolean."
            )

        if not isinstance(self.access_token, str):

            raise MLResearchConfigError(
                "Invalid research access token type."
            )

        if self.access_token:

            if not validate_access_token(
                self.access_token
            ):

                raise MLResearchConfigError(
                    "Invalid research access token format."
                )

        if self.enabled:

            if not validate_access_token(
                self.access_token
            ):

                raise MLResearchConfigError(
                    "A valid access token is required "
                    "when research access is enabled."
                )

    @classmethod
    def from_environment(cls):

        raw_enabled = os.getenv(
            "CHATBOT_RESEARCH_ENABLED",
            "false",
        ).strip().lower()

        if raw_enabled not in (
            "true",
            "false",
        ):

            raise MLResearchConfigError(
                "Invalid research enabled configuration."
            )

        token = os.getenv(
            "CHATBOT_RESEARCH_ACCESS_TOKEN",
            "",
        )

        return cls(
            enabled=raw_enabled == "true",
            access_token=token,
        )

    def get_summary(self):

        return {
            "research_enabled": self.enabled,
            "access_token_configured": bool(
                self.access_token
            ),
            "mode": RESEARCH_MODE,
            "clinical_use_allowed": False,
            "patient_consumption_allowed": False,
            "live_prediction_api_required": False,
            "gemini_required": False,
        }


def main():

    print("=" * 70)
    print("NUTRICARE AI - RESEARCH ACCESS CONFIGURATION")
    print("=" * 70)

    config = ResearchAccessConfig.from_environment()

    summary = config.get_summary()

    for key, value in summary.items():

        print(f"{key}: {value}")

    assert config.enabled is False

    assert "access_token" not in summary

    print("\nDefault disabled configuration: PASS")

    print("Secret exclusion: PASS")

    print("Overall verification: PASS")

    print("=" * 70)


if __name__ == "__main__":

    main()
