"""
NutriCare AI - Medical Source Registry Configuration.

Defines immutable paths, supported formats, supported medical document
languages, planned medical knowledge domains, fail-closed defaults,
and safe path resolution helpers for the RAG medical source registry.

Offline governance configuration only. No network access or model loading.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from urllib.parse import urlsplit


# ==========================================================
# DIRECTORY AND FILE PATH RESOLUTION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent.parent.parent

MEDICAL_KB_DIR = BASE_DIR / "knowledge_base" / "medical"

SOURCE_REGISTRY_DIR = MEDICAL_KB_DIR / "sources"

APPROVED_ORGANIZATIONS_PATH = (
    SOURCE_REGISTRY_DIR / "approved_organizations.json"
)

MEDICAL_SOURCE_REGISTRY_PATH = (
    SOURCE_REGISTRY_DIR / "medical_source_registry.json"
)

MEDICAL_SOURCE_POLICY_PATH = (
    SOURCE_REGISTRY_DIR / "medical_source_policy.json"
)


# ==========================================================
# SCHEMA VERSIONING AND SIZE LIMITS
# ==========================================================

REGISTRY_SCHEMA_VERSION = "1.0.0"

SUPPORTED_SCHEMA_VERSIONS = ("1.0.0",)

MAX_REGISTRY_FILE_BYTES = 5 * 1024 * 1024  # 5 MiB


# ==========================================================
# SUPPORTED DOCUMENT FORMATS AND LANGUAGES
# ==========================================================

SUPPORTED_DOCUMENT_FORMATS = ("pdf", "html", "txt", "md")

DOCUMENT_FORMAT_EXTENSIONS = MappingProxyType({
    "pdf": (".pdf",),
    "html": (".html", ".htm"),
    "txt": (".txt",),
    "md": (".md",),
})

SUPPORTED_DOCUMENT_EXTENSIONS = (
    ".pdf",
    ".html",
    ".htm",
    ".txt",
    ".md",
)

SUPPORTED_DOCUMENT_TYPES = (
    "pdf",
    "html",
    "txt",
    "md",
    "guideline",
    "fact_sheet",
    "manual",
    "reference",
)

# Official medical source document languages only.
# Tanglish is reserved as a future user query language and is NOT
# classified as an official medical source document language.
SUPPORTED_LANGUAGES = ("en", "ta")

LANGUAGE_NAMES = MappingProxyType({
    "en": "English",
    "ta": "Tamil",
})

FUTURE_QUERY_LANGUAGES = ("tanglish",)


# ==========================================================
# PLANNED MEDICAL KNOWLEDGE DOMAINS
# ==========================================================

SUPPORTED_MEDICAL_DOMAINS = (
    "general_nutrition",
    "diabetes",
    "prediabetes",
    "hypertension",
    "masld",
    "obesity",
    "cardiovascular_disease",
    "dyslipidemia",
    "thyroid_disorders",
    "chronic_kidney_disease",
    "pcos",
    "anemia",
    "digestive_disorders",
    "food_allergies",
    "food_intolerances",
    "seasonal_nutrition",
    "hydration",
    "physical_activity",
    "general_medication_education",
    "emergency_guidance",
    "ncd_prevention",
)


# ==========================================================
# REVIEW AND FAIL-CLOSED SAFETY DEFAULTS
# ==========================================================

DEFAULT_FAIL_CLOSED = True
DEFAULT_INGESTION_ALLOWED = False
DEFAULT_PATIENT_FACING_ALLOWED = False
CLINICAL_USE_ALLOWED = False

REQUIRE_ORGANIZATION_VERIFICATION = True
REQUIRE_SOURCE_AUTHENTICITY = True
REQUIRE_LICENSE_VERIFICATION = True
REQUIRE_USAGE_PERMISSION = True
REQUIRE_FILE_INTEGRITY = True
REQUIRE_CLINICAL_REVIEW = True
REQUIRE_HUMAN_REVIEWER = True

DEFAULT_REVIEW_VALIDITY_DAYS = 365
MIN_REVIEW_VALIDITY_DAYS = 1
MAX_REVIEW_VALIDITY_DAYS = 730


_HOSTNAME_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_RESERVED_LOCAL_SUFFIXES = (
    ".localhost",
    ".local",
    ".internal",
    ".lan",
    ".home",
    ".corp",
)


class SourceConfigError(ValueError):
    """Raised when source configuration or path resolution is unsafe or invalid."""


def _is_ip_literal_or_obfuscated(hostname: str) -> bool:
    """Return True if hostname is an IP literal or numeric/hex IP obfuscation."""
    try:
        ipaddress.ip_address(hostname)
        return True
    except ValueError:
        pass

    try:
        socket.inet_aton(hostname)
        return True
    except OSError:
        pass

    return False


def validate_https_url(
    url: object,
    *,
    allowed_domains: tuple[str, ...] | frozenset[str] | list[str] | None = None,
    field_name: str = "url",
) -> str:
    """
    Validate an official HTTPS URL offline without performing network calls.

    Rejects non-HTTPS schemes, embedded credentials, unexpected ports,
    localhost, private/public IP literals, obfuscated IP addresses,
    non-ASCII hostnames, and domains outside `allowed_domains`.
    """
    if not isinstance(url, str):
        raise SourceConfigError(f"{field_name} must be a string.")

    cleaned = url.strip()
    if not cleaned:
        raise SourceConfigError(f"{field_name} cannot be empty.")

    if any(ch.isspace() or ord(ch) < 32 for ch in cleaned) or "\\" in cleaned:
        raise SourceConfigError(f"{field_name} contains unsafe characters.")

    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() != "https":
        raise SourceConfigError(f"{field_name} must use HTTPS.")

    if (
        "@" in parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
    ):
        raise SourceConfigError(
            f"{field_name} must not contain embedded credentials."
        )

    if parsed.port not in (None, 443):
        raise SourceConfigError(f"{field_name} contains an unexpected port.")

    if not parsed.hostname:
        raise SourceConfigError(f"{field_name} is missing a valid hostname.")

    hostname = parsed.hostname.lower()
    if (
        not hostname.isascii()
        or hostname.endswith(".")
        or ".." in hostname
        or "." not in hostname
    ):
        raise SourceConfigError(f"{field_name} hostname is invalid.")

    if hostname in {"localhost", "localhost.localdomain"} or any(
        hostname.endswith(suffix) for suffix in _RESERVED_LOCAL_SUFFIXES
    ):
        raise SourceConfigError(
            f"{field_name} cannot target localhost or local network names."
        )

    if _is_ip_literal_or_obfuscated(hostname):
        raise SourceConfigError(
            f"{field_name} cannot use an IP literal or numeric host."
        )

    labels = hostname.split(".")
    if any(not _HOSTNAME_LABEL_RE.fullmatch(label) for label in labels):
        raise SourceConfigError(f"{field_name} contains invalid hostname labels.")

    if labels[-1].isdigit():
        raise SourceConfigError(f"{field_name} TLD cannot be numeric.")

    if allowed_domains is not None:
        normalized_allowed = {domain.strip().lower() for domain in allowed_domains}
        if hostname not in normalized_allowed:
            raise SourceConfigError(
                f"{field_name} host '{hostname}' is not in allowed official domains."
            )

    return cleaned


def _is_junction_or_symlink(path: Path) -> bool:
    """Return True if path is a symlink or Windows directory junction."""
    if path.is_symlink():
        return True
    is_junction = getattr(os.path, "isjunction", None)
    if callable(is_junction):
        return bool(is_junction(path))
    return False


def resolve_safe_path(
    target_path: str | Path,
    allowed_root: Path = MEDICAL_KB_DIR,
    *,
    allow_absolute: bool = False,
) -> Path:
    """
    Resolve a filesystem path safely inside an authorized root directory.

    Rejects null bytes, parent traversal segments, symlinks, Windows
    directory junctions, and any target resolving outside `allowed_root`.
    """
    if isinstance(target_path, str):
        raw = target_path.strip()
        if not raw:
            raise SourceConfigError("Path cannot be empty.")
        if "\x00" in raw:
            raise SourceConfigError("Path contains null byte.")
        candidate = Path(raw)
    elif isinstance(target_path, Path):
        raw = str(target_path)
        if not raw or "\x00" in raw:
            raise SourceConfigError("Invalid Path object.")
        candidate = target_path
    else:
        raise SourceConfigError("Path must be a string or Path.")

    if not allow_absolute and (candidate.is_absolute() or candidate.drive):
        raise SourceConfigError(
            "Absolute or drive-qualified paths are not allowed."
        )

    if ".." in candidate.parts:
        raise SourceConfigError("Parent directory traversal is not allowed.")

    if _is_junction_or_symlink(allowed_root):
        raise SourceConfigError("Allowed root cannot be a symlink or junction.")

    root_abs = Path(os.path.abspath(allowed_root))
    combined = candidate if candidate.is_absolute() else allowed_root / candidate
    combined_abs = Path(os.path.abspath(combined))

    if not combined_abs.is_relative_to(root_abs):
        raise SourceConfigError(
            "Target path escapes authorized directory."
        )

    # Walk every segment under allowed_root to catch live or dangling symlinks/junctions.
    probe = allowed_root
    for part in combined_abs.relative_to(root_abs).parts:
        probe = probe / part
        if _is_junction_or_symlink(probe):
            raise SourceConfigError(
                "Symlink or directory junction is not permitted in path."
            )

    root_resolved = allowed_root.resolve()
    resolved = combined.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise SourceConfigError(
            "Resolved path escapes authorized directory."
        )

    return resolved


@dataclass(frozen=True, slots=True)
class SourceRegistryConfig:
    """Immutable configuration enforcing fail-closed medical source governance."""

    base_dir: Path = BASE_DIR
    medical_kb_dir: Path = MEDICAL_KB_DIR
    source_registry_dir: Path = SOURCE_REGISTRY_DIR
    organizations_path: Path = APPROVED_ORGANIZATIONS_PATH
    document_registry_path: Path = MEDICAL_SOURCE_REGISTRY_PATH
    policy_path: Path = MEDICAL_SOURCE_POLICY_PATH
    schema_version: str = REGISTRY_SCHEMA_VERSION
    max_registry_file_bytes: int = MAX_REGISTRY_FILE_BYTES
    review_validity_days: int = DEFAULT_REVIEW_VALIDITY_DAYS
    fail_closed: bool = DEFAULT_FAIL_CLOSED
    default_ingestion_allowed: bool = DEFAULT_INGESTION_ALLOWED
    patient_facing_allowed: bool = DEFAULT_PATIENT_FACING_ALLOWED
    clinical_use_allowed: bool = CLINICAL_USE_ALLOWED
    require_organization_verification: bool = REQUIRE_ORGANIZATION_VERIFICATION
    require_source_authenticity: bool = REQUIRE_SOURCE_AUTHENTICITY
    require_license_verification: bool = REQUIRE_LICENSE_VERIFICATION
    require_usage_permission: bool = REQUIRE_USAGE_PERMISSION
    require_file_integrity: bool = REQUIRE_FILE_INTEGRITY
    require_clinical_review: bool = REQUIRE_CLINICAL_REVIEW
    require_human_reviewer: bool = REQUIRE_HUMAN_REVIEWER

    def __post_init__(self) -> None:
        if self.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise SourceConfigError("Unsupported registry schema version.")

        if (
            isinstance(self.max_registry_file_bytes, bool)
            or not isinstance(self.max_registry_file_bytes, int)
            or not 1024 <= self.max_registry_file_bytes <= 50 * 1024 * 1024
        ):
            raise SourceConfigError("Invalid max_registry_file_bytes setting.")

        if (
            isinstance(self.review_validity_days, bool)
            or not isinstance(self.review_validity_days, int)
            or not (
                MIN_REVIEW_VALIDITY_DAYS
                <= self.review_validity_days
                <= MAX_REVIEW_VALIDITY_DAYS
            )
        ):
            raise SourceConfigError("Invalid review_validity_days setting.")

        # Mandatory safety invariants cannot be relaxed via configuration.
        mandatory_true = (
            ("fail_closed", self.fail_closed),
            ("require_organization_verification", self.require_organization_verification),
            ("require_source_authenticity", self.require_source_authenticity),
            ("require_license_verification", self.require_license_verification),
            ("require_usage_permission", self.require_usage_permission),
            ("require_file_integrity", self.require_file_integrity),
            ("require_clinical_review", self.require_clinical_review),
            ("require_human_reviewer", self.require_human_reviewer),
        )
        for name, value in mandatory_true:
            if value is not True:
                raise SourceConfigError(
                    f"Mandatory governance setting '{name}' must remain True."
                )

        if self.default_ingestion_allowed is not False:
            raise SourceConfigError(
                "default_ingestion_allowed must remain False."
            )
        if self.patient_facing_allowed is not False:
            raise SourceConfigError(
                "patient_facing_allowed must remain False."
            )
        if self.clinical_use_allowed is not False:
            raise SourceConfigError(
                "clinical_use_allowed must remain False."
            )

        kb_root = self.medical_kb_dir.resolve()
        reg_root = self.source_registry_dir.resolve()
        if not reg_root.is_relative_to(kb_root):
            raise SourceConfigError(
                "source_registry_dir must reside inside medical_kb_dir."
            )

        for label, file_path in (
            ("organizations_path", self.organizations_path),
            ("document_registry_path", self.document_registry_path),
            ("policy_path", self.policy_path),
        ):
            resolved_file = resolve_safe_path(
                file_path,
                allowed_root=self.source_registry_dir,
                allow_absolute=True,
            )
            if resolved_file.suffix.lower() != ".json":
                raise SourceConfigError(
                    f"{label} must point to a .json file."
                )
