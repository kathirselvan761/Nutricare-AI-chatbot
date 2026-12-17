"""
NutriCare AI - Medical Document Collection Configuration.

Defines conservative collection limits, authorized raw/metadata/manifest paths,
MIME allowlists, safe filename generation, and non-relaxable governance defaults.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from chatbot.rag.source_config import (
    BASE_DIR,
    CLINICAL_USE_ALLOWED,
    DEFAULT_FAIL_CLOSED,
    DEFAULT_INGESTION_ALLOWED,
    DEFAULT_PATIENT_FACING_ALLOWED,
    MEDICAL_KB_DIR,
    REGISTRY_SCHEMA_VERSION,
    REQUIRE_CLINICAL_REVIEW,
    REQUIRE_HUMAN_REVIEWER,
    REQUIRE_LICENSE_VERIFICATION,
    SOURCE_REGISTRY_DIR,
    SUPPORTED_DOCUMENT_EXTENSIONS,
    SUPPORTED_DOCUMENT_FORMATS,
    SourceConfigError,
    resolve_safe_path,
)


# ==========================================================
# COLLECTION DIRECTORY AND FILE PATHS
# ==========================================================

RAW_MEDICAL_DIR = MEDICAL_KB_DIR / "raw"
CANDIDATE_METADATA_DIR = MEDICAL_KB_DIR / "metadata"
TEMP_DOWNLOAD_DIR = RAW_MEDICAL_DIR / ".tmp"

ORG_VERIFICATION_EVIDENCE_PATH = (
    SOURCE_REGISTRY_DIR / "organization_verification_evidence.json"
)
DISCOVERY_MANIFEST_PATH = (
    SOURCE_REGISTRY_DIR / "document_discovery_manifest.json"
)
COLLECTION_MANIFEST_PATH = SOURCE_REGISTRY_DIR / "collection_manifest.json"
CLINICAL_REVIEW_QUEUE_PATH = (
    SOURCE_REGISTRY_DIR / "clinical_review_queue.json"
)
BLOCKED_SOURCES_PATH = SOURCE_REGISTRY_DIR / "blocked_sources.json"


# ==========================================================
# CONSERVATIVE PROTOTYPE COLLECTION LIMITS
# ==========================================================

MAX_DOCUMENT_BYTES = 25 * 1024 * 1024  # 25 MiB
MAX_DECOMPRESSED_BYTES = 25 * 1024 * 1024  # 25 MiB
MAX_TOTAL_COLLECTION_BYTES = 250 * 1024 * 1024  # 250 MiB
MAX_DOCUMENT_DOWNLOADS = 25
MAX_REDIRECTS = 3
MAX_RETRIES = 2
REQUEST_TIMEOUT_SECONDS = 60.0
CONNECT_TIMEOUT_SECONDS = 15.0
MIN_REQUEST_DELAY_SECONDS = 1.0

HARD_MAX_DOCUMENT_BYTES = 50 * 1024 * 1024
HARD_MAX_TOTAL_COLLECTION_BYTES = 500 * 1024 * 1024
HARD_MAX_DOCUMENT_DOWNLOADS = 50
HARD_MAX_REDIRECTS = 5
HARD_MAX_RETRIES = 3
HARD_MAX_TIMEOUT_SECONDS = 120.0

USER_AGENT = (
    "NutriCareAI-MedicalSourceCollector/1.0 "
    "(Research-Only; Read-Only-Governance)"
)

ALLOWED_CONTENT_TYPES = MappingProxyType({
    "pdf": frozenset({"application/pdf"}),
    "html": frozenset({"text/html", "application/xhtml+xml"}),
    "txt": frozenset({"text/plain"}),
    "md": frozenset({"text/markdown", "text/plain", "text/x-markdown"}),
})

FORMAT_DEFAULT_EXTENSION = MappingProxyType({
    "pdf": ".pdf",
    "html": ".html",
    "txt": ".txt",
    "md": ".md",
})

_SAFE_STEM_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")
_SAFE_FILENAME_RE = re.compile(
    r"^[a-z0-9][a-z0-9_-]{2,63}\.(?:pdf|html|htm|txt|md)$"
)


class CollectionConfigError(ValueError):
    """Raised when collection configuration or filename generation is unsafe."""


def generate_safe_filename(
    source_id: str,
    document_format: str,
) -> str:
    """Generate a deterministic, traversal-free filename inside raw/."""
    if not isinstance(source_id, str):
        raise CollectionConfigError("source_id must be a string.")
    stem = source_id.strip().lower()
    if not _SAFE_STEM_RE.fullmatch(stem):
        raise CollectionConfigError(
            "source_id contains unsafe characters for filename generation."
        )
    if document_format not in SUPPORTED_DOCUMENT_FORMATS:
        raise CollectionConfigError(
            f"Unsupported document format for download: {document_format!r}"
        )
    ext = FORMAT_DEFAULT_EXTENSION[document_format]
    filename = f"{stem}{ext}"
    if not _SAFE_FILENAME_RE.fullmatch(filename):
        raise CollectionConfigError("Generated filename failed safety validation.")
    return filename


def validate_safe_filename(filename: str) -> str:
    """Verify a filename strictly matches safe lowercase stem + allowed extension."""
    if not isinstance(filename, str) or not _SAFE_FILENAME_RE.fullmatch(filename):
        raise CollectionConfigError(f"Unsafe filename: {filename!r}")
    return filename


def resolve_raw_document_path(
    filename: str,
    *,
    raw_dir: Path = RAW_MEDICAL_DIR,
) -> Path:
    """Safely resolve a target raw document path without traversal or symlink escapes."""
    safe_name = validate_safe_filename(filename)
    try:
        resolved = resolve_safe_path(
            safe_name,
            allowed_root=raw_dir,
            allow_absolute=False,
        )
    except SourceConfigError as error:
        raise CollectionConfigError(str(error)) from None
    if resolved.suffix.lower() not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise CollectionConfigError("Unsupported raw document extension.")
    return resolved


@dataclass(frozen=True, slots=True)
class CollectionConfig:
    """Immutable, fail-closed configuration for medical document collection."""

    base_dir: Path = BASE_DIR
    medical_kb_dir: Path = MEDICAL_KB_DIR
    raw_dir: Path = RAW_MEDICAL_DIR
    metadata_dir: Path = CANDIDATE_METADATA_DIR
    temp_dir: Path = TEMP_DOWNLOAD_DIR
    source_registry_dir: Path = SOURCE_REGISTRY_DIR
    org_evidence_path: Path = ORG_VERIFICATION_EVIDENCE_PATH
    discovery_manifest_path: Path = DISCOVERY_MANIFEST_PATH
    collection_manifest_path: Path = COLLECTION_MANIFEST_PATH
    clinical_review_queue_path: Path = CLINICAL_REVIEW_QUEUE_PATH
    blocked_sources_path: Path = BLOCKED_SOURCES_PATH
    schema_version: str = REGISTRY_SCHEMA_VERSION
    max_document_bytes: int = MAX_DOCUMENT_BYTES
    max_decompressed_bytes: int = MAX_DECOMPRESSED_BYTES
    max_total_collection_bytes: int = MAX_TOTAL_COLLECTION_BYTES
    max_document_downloads: int = MAX_DOCUMENT_DOWNLOADS
    max_redirects: int = MAX_REDIRECTS
    max_retries: int = MAX_RETRIES
    request_timeout_seconds: float = REQUEST_TIMEOUT_SECONDS
    connect_timeout_seconds: float = CONNECT_TIMEOUT_SECONDS
    min_request_delay_seconds: float = MIN_REQUEST_DELAY_SECONDS
    sequential_only: bool = True
    verify_tls: bool = True
    trust_env: bool = False
    fail_closed: bool = DEFAULT_FAIL_CLOSED
    require_license_verification: bool = REQUIRE_LICENSE_VERIFICATION
    require_clinical_review: bool = REQUIRE_CLINICAL_REVIEW
    require_human_reviewer: bool = REQUIRE_HUMAN_REVIEWER
    allow_automatic_approval: bool = DEFAULT_INGESTION_ALLOWED
    patient_facing_allowed: bool = DEFAULT_PATIENT_FACING_ALLOWED
    clinical_use_allowed: bool = CLINICAL_USE_ALLOWED

    def __post_init__(self) -> None:
        self._validate_numeric_bounds()
        self._validate_safety_invariants()
        self._validate_directories()

    def _validate_numeric_bounds(self) -> None:
        int_checks = (
            ("max_document_bytes", self.max_document_bytes, 1024, HARD_MAX_DOCUMENT_BYTES),
            ("max_decompressed_bytes", self.max_decompressed_bytes, 1024, HARD_MAX_DOCUMENT_BYTES),
            (
                "max_total_collection_bytes",
                self.max_total_collection_bytes,
                1024,
                HARD_MAX_TOTAL_COLLECTION_BYTES,
            ),
            ("max_document_downloads", self.max_document_downloads, 1, HARD_MAX_DOCUMENT_DOWNLOADS),
            ("max_redirects", self.max_redirects, 0, HARD_MAX_REDIRECTS),
            ("max_retries", self.max_retries, 0, HARD_MAX_RETRIES),
        )
        for name, value, low, high in int_checks:
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not low <= value <= high
            ):
                raise CollectionConfigError(f"Invalid {name}: {value!r}")

        if self.max_total_collection_bytes < self.max_document_bytes:
            raise CollectionConfigError(
                "max_total_collection_bytes cannot be smaller than max_document_bytes."
            )

        for name, value, low, high in (
            ("request_timeout_seconds", self.request_timeout_seconds, 1.0, HARD_MAX_TIMEOUT_SECONDS),
            ("connect_timeout_seconds", self.connect_timeout_seconds, 1.0, HARD_MAX_TIMEOUT_SECONDS),
            ("min_request_delay_seconds", self.min_request_delay_seconds, 0.0, 30.0),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not low <= float(value) <= high
            ):
                raise CollectionConfigError(f"Invalid {name}: {value!r}")

        if self.connect_timeout_seconds > self.request_timeout_seconds:
            raise CollectionConfigError(
                "connect_timeout_seconds cannot exceed request_timeout_seconds."
            )

    def _validate_safety_invariants(self) -> None:
        must_be_true = (
            ("sequential_only", self.sequential_only),
            ("verify_tls", self.verify_tls),
            ("fail_closed", self.fail_closed),
            ("require_license_verification", self.require_license_verification),
            ("require_clinical_review", self.require_clinical_review),
            ("require_human_reviewer", self.require_human_reviewer),
        )
        for name, value in must_be_true:
            if value is not True:
                raise CollectionConfigError(
                    f"Mandatory safety configuration '{name}' must remain True."
                )

        must_be_false = (
            ("trust_env", self.trust_env),
            ("allow_automatic_approval", self.allow_automatic_approval),
            ("patient_facing_allowed", self.patient_facing_allowed),
            ("clinical_use_allowed", self.clinical_use_allowed),
        )
        for name, value in must_be_false:
            if value is not False:
                raise CollectionConfigError(
                    f"Mandatory safety configuration '{name}' must remain False."
                )

    def _validate_directories(self) -> None:
        kb_root = self.medical_kb_dir.resolve()
        for label, sub_dir in (
            ("raw_dir", self.raw_dir),
            ("metadata_dir", self.metadata_dir),
            ("temp_dir", self.temp_dir),
            ("source_registry_dir", self.source_registry_dir),
        ):
            try:
                resolve_safe_path(sub_dir, allowed_root=kb_root, allow_absolute=True)
            except SourceConfigError as error:
                raise CollectionConfigError(
                    f"Unsafe directory for {label}: {error}"
                ) from None

        try:
            resolve_safe_path(
                self.temp_dir,
                allowed_root=self.raw_dir,
                allow_absolute=True,
            )
        except SourceConfigError as error:
            raise CollectionConfigError(
                f"temp_dir must reside inside raw_dir: {error}"
            ) from None

        for label, path in (
            ("org_evidence_path", self.org_evidence_path),
            ("discovery_manifest_path", self.discovery_manifest_path),
            ("collection_manifest_path", self.collection_manifest_path),
            ("clinical_review_queue_path", self.clinical_review_queue_path),
            ("blocked_sources_path", self.blocked_sources_path),
        ):
            try:
                resolved = resolve_safe_path(
                    path,
                    allowed_root=self.source_registry_dir,
                    allow_absolute=True,
                )
            except SourceConfigError as error:
                raise CollectionConfigError(
                    f"Unsafe manifest path for {label}: {error}"
                ) from None
            if resolved.suffix.lower() != ".json":
                raise CollectionConfigError(f"{label} must be a .json file.")
