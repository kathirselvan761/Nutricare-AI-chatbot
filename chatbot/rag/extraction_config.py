"""
NutriCare AI - Medical Document Extraction Configuration.

Defines immutable filesystem paths, fail-closed resource limits, parser
metadata, safe filename validation, and candidate-review output isolation for
offline STEP 12.6 medical document extraction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from chatbot.rag.collection_config import (
    CANDIDATE_METADATA_DIR,
    COLLECTION_MANIFEST_PATH,
    MAX_DOCUMENT_BYTES,
    RAW_MEDICAL_DIR,
)
from chatbot.rag.source_config import (
    BASE_DIR,
    CLINICAL_USE_ALLOWED,
    DEFAULT_FAIL_CLOSED,
    DEFAULT_INGESTION_ALLOWED,
    DEFAULT_PATIENT_FACING_ALLOWED,
    MEDICAL_KB_DIR,
    REGISTRY_SCHEMA_VERSION,
    SOURCE_REGISTRY_DIR,
    SUPPORTED_DOCUMENT_FORMATS,
    SUPPORTED_LANGUAGES,
    SourceConfigError,
    resolve_safe_path,
)


# ==========================================================
# DIRECTORY AND FILE PATH RESOLUTION
# ==========================================================

PROCESSED_MEDICAL_DIR = MEDICAL_KB_DIR / "processed"
CANDIDATE_REVIEW_DIR = PROCESSED_MEDICAL_DIR / "candidate_review"
EXTRACTION_METADATA_DIR = CANDIDATE_METADATA_DIR / "extraction"
EXTRACTION_MANIFEST_PATH = SOURCE_REGISTRY_DIR / "extraction_manifest.json"


# ==========================================================
# VERSIONING, FORMATS AND LANGUAGES
# ==========================================================

EXTRACTION_SCHEMA_VERSION = REGISTRY_SCHEMA_VERSION
PARSER_VERSION = "nutricare-extractor/1.0.0"

SUPPORTED_EXTRACTION_FORMATS = SUPPORTED_DOCUMENT_FORMATS
SUPPORTED_EXTRACTION_LANGUAGES = SUPPORTED_LANGUAGES
ALLOWED_TEXT_ENCODINGS = ("utf-8", "utf-8-sig")


# ==========================================================
# RESOURCE LIMITS (PROTOTYPE DEFAULTS & HARD UPPER BOUNDS)
# ==========================================================

MAX_INPUT_FILE_BYTES = MAX_DOCUMENT_BYTES  # 25 MiB (collection ceiling)
MAX_EXTRACTED_CHARS = 2_000_000  # 2,000,000 chars per document
MAX_PDF_PAGES = 500
MAX_CONTENT_BLOCKS = 10_000
PARSING_TIMEOUT_SECONDS = 60.0

HARD_MAX_INPUT_FILE_BYTES = MAX_DOCUMENT_BYTES  # Never exceed collection limit
HARD_MAX_EXTRACTED_CHARS = 5_000_000
HARD_MAX_PDF_PAGES = 1_000
HARD_MAX_CONTENT_BLOCKS = 25_000
HARD_MAX_PARSING_TIMEOUT_SECONDS = 120.0

_FORBIDDEN_OUTPUT_DIR_NAMES = frozenset({
    "processed",
    "chunks",
    "indexes",
    "production",
    "approved",
    "raw",
    "sources",
})

_SAFE_OUTPUT_STEM_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")
_SAFE_OUTPUT_FILENAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}\.json$")


class ExtractionConfigError(ValueError):
    """Raised when extraction configuration or output path resolution is unsafe."""


def generate_extraction_output_filename(source_id: str) -> str:
    """Generate a deterministic, traversal-free JSON filename from source_id."""
    if not isinstance(source_id, str):
        raise ExtractionConfigError("source_id must be a string.")
    stem = source_id.strip().lower()
    if not _SAFE_OUTPUT_STEM_RE.fullmatch(stem):
        raise ExtractionConfigError(
            "source_id contains unsafe characters for extraction filename."
        )
    filename = f"{stem}.json"
    if not _SAFE_OUTPUT_FILENAME_RE.fullmatch(filename):
        raise ExtractionConfigError("Generated extraction filename failed safety check.")
    return filename


def resolve_candidate_review_path(
    source_id: str,
    *,
    candidate_review_dir: Path = CANDIDATE_REVIEW_DIR,
) -> Path:
    """Safely resolve a candidate-review output JSON path inside candidate_review/."""
    filename = generate_extraction_output_filename(source_id)
    try:
        return resolve_safe_path(
            filename,
            allowed_root=candidate_review_dir,
            allow_absolute=False,
        )
    except SourceConfigError as error:
        raise ExtractionConfigError(str(error)) from None


def resolve_extraction_metadata_path(
    source_id: str,
    *,
    extraction_metadata_dir: Path = EXTRACTION_METADATA_DIR,
) -> Path:
    """Safely resolve a per-document extraction metadata path inside metadata/extraction/."""
    filename = generate_extraction_output_filename(source_id)
    try:
        return resolve_safe_path(
            filename,
            allowed_root=extraction_metadata_dir,
            allow_absolute=False,
        )
    except SourceConfigError as error:
        raise ExtractionConfigError(str(error)) from None


@dataclass(frozen=True, slots=True)
class ExtractionConfig:
    """Immutable, fail-closed configuration for offline document extraction."""

    base_dir: Path = BASE_DIR
    medical_kb_dir: Path = MEDICAL_KB_DIR
    raw_dir: Path = RAW_MEDICAL_DIR
    metadata_dir: Path = CANDIDATE_METADATA_DIR
    processed_dir: Path = PROCESSED_MEDICAL_DIR
    candidate_review_dir: Path = CANDIDATE_REVIEW_DIR
    extraction_metadata_dir: Path = EXTRACTION_METADATA_DIR
    source_registry_dir: Path = SOURCE_REGISTRY_DIR
    collection_manifest_path: Path = COLLECTION_MANIFEST_PATH
    extraction_manifest_path: Path = EXTRACTION_MANIFEST_PATH
    schema_version: str = EXTRACTION_SCHEMA_VERSION
    parser_version: str = PARSER_VERSION
    max_input_file_bytes: int = MAX_INPUT_FILE_BYTES
    max_extracted_chars: int = MAX_EXTRACTED_CHARS
    max_pdf_pages: int = MAX_PDF_PAGES
    max_content_blocks: int = MAX_CONTENT_BLOCKS
    parsing_timeout_seconds: float = PARSING_TIMEOUT_SECONDS
    use_subprocess_timeout: bool = False
    fail_closed: bool = DEFAULT_FAIL_CLOSED
    require_extraction_permission: bool = True
    require_raw_integrity_check: bool = True
    require_clinical_review_preservation: bool = True
    enforce_timeouts: bool = True
    truncate_on_limit: bool = False
    allow_automatic_approval: bool = DEFAULT_INGESTION_ALLOWED
    patient_facing_allowed: bool = DEFAULT_PATIENT_FACING_ALLOWED
    clinical_use_allowed: bool = CLINICAL_USE_ALLOWED
    allow_network_fetches: bool = False

    def __post_init__(self) -> None:
        self._validate_bounds()
        self._validate_safety_invariants()
        self._validate_directories()

    def _validate_bounds(self) -> None:
        if not isinstance(self.schema_version, str) or self.schema_version != "1.0.0":
            raise ExtractionConfigError(
                f"Unsupported extraction schema version: {self.schema_version!r}"
            )
        if not isinstance(self.parser_version, str) or not self.parser_version.strip():
            raise ExtractionConfigError("parser_version cannot be empty.")

        int_limits = (
            ("max_input_file_bytes", self.max_input_file_bytes, 1024, HARD_MAX_INPUT_FILE_BYTES),
            ("max_extracted_chars", self.max_extracted_chars, 256, HARD_MAX_EXTRACTED_CHARS),
            ("max_pdf_pages", self.max_pdf_pages, 1, HARD_MAX_PDF_PAGES),
            ("max_content_blocks", self.max_content_blocks, 10, HARD_MAX_CONTENT_BLOCKS),
        )
        for name, value, low, high in int_limits:
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or not low <= value <= high
            ):
                raise ExtractionConfigError(f"Invalid {name}: {value!r}")

        if (
            isinstance(self.parsing_timeout_seconds, bool)
            or not isinstance(self.parsing_timeout_seconds, (int, float))
            or not 0.1 <= float(self.parsing_timeout_seconds) <= HARD_MAX_PARSING_TIMEOUT_SECONDS
        ):
            raise ExtractionConfigError(
                f"Invalid parsing_timeout_seconds: {self.parsing_timeout_seconds!r}"
            )

    def _validate_safety_invariants(self) -> None:
        must_be_true = (
            ("fail_closed", self.fail_closed),
            ("require_extraction_permission", self.require_extraction_permission),
            ("require_raw_integrity_check", self.require_raw_integrity_check),
            (
                "require_clinical_review_preservation",
                self.require_clinical_review_preservation,
            ),
            ("enforce_timeouts", self.enforce_timeouts),
        )
        for name, value in must_be_true:
            if value is not True:
                raise ExtractionConfigError(
                    f"Mandatory safety configuration '{name}' must remain True."
                )

        must_be_false = (
            ("truncate_on_limit", self.truncate_on_limit),
            ("allow_automatic_approval", self.allow_automatic_approval),
            ("patient_facing_allowed", self.patient_facing_allowed),
            ("clinical_use_allowed", self.clinical_use_allowed),
            ("allow_network_fetches", self.allow_network_fetches),
        )
        for name, value in must_be_false:
            if value is not False:
                raise ExtractionConfigError(
                    f"Mandatory safety configuration '{name}' must remain False."
                )

    def _validate_directories(self) -> None:
        kb_root = self.medical_kb_dir.resolve()
        for label, sub_dir in (
            ("raw_dir", self.raw_dir),
            ("metadata_dir", self.metadata_dir),
            ("processed_dir", self.processed_dir),
            ("candidate_review_dir", self.candidate_review_dir),
            ("extraction_metadata_dir", self.extraction_metadata_dir),
            ("source_registry_dir", self.source_registry_dir),
        ):
            try:
                resolve_safe_path(sub_dir, allowed_root=kb_root, allow_absolute=True)
            except SourceConfigError as error:
                raise ExtractionConfigError(
                    f"Unsafe directory for {label}: {error}"
                ) from None

        try:
            review_resolved = resolve_safe_path(
                self.candidate_review_dir,
                allowed_root=self.processed_dir,
                allow_absolute=True,
            )
        except SourceConfigError as error:
            raise ExtractionConfigError(
                f"candidate_review_dir must reside inside processed_dir: {error}"
            ) from None

        if (
            review_resolved == self.processed_dir.resolve()
            or review_resolved.name.lower() in _FORBIDDEN_OUTPUT_DIR_NAMES
        ):
            raise ExtractionConfigError(
                "candidate_review_dir must be a dedicated subfolder separate from production ingestion directories."
            )

        try:
            meta_ext_resolved = resolve_safe_path(
                self.extraction_metadata_dir,
                allowed_root=self.metadata_dir,
                allow_absolute=True,
            )
        except SourceConfigError as error:
            raise ExtractionConfigError(
                f"extraction_metadata_dir must reside inside metadata_dir: {error}"
            ) from None

        if meta_ext_resolved == self.metadata_dir.resolve():
            raise ExtractionConfigError(
                "extraction_metadata_dir must remain isolated from candidate metadata root."
            )

        for label, json_path in (
            ("collection_manifest_path", self.collection_manifest_path),
            ("extraction_manifest_path", self.extraction_manifest_path),
        ):
            try:
                resolved = resolve_safe_path(
                    json_path,
                    allowed_root=self.source_registry_dir,
                    allow_absolute=True,
                )
            except SourceConfigError as error:
                raise ExtractionConfigError(
                    f"Unsafe manifest path for {label}: {error}"
                ) from None
            if resolved.suffix.lower() != ".json":
                raise ExtractionConfigError(f"{label} must be a .json file.")
