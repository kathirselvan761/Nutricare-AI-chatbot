"""
NutriCare AI - Medical Text Cleaning & Section-Aware Chunking Configuration.

Defines immutable candidate-review isolation directories, provisional token
sizing parameters, freshness policies, safe path helpers, and fail-closed
safety invariants for STEP 12.7.

Provisional development bounds (180-220 target / 256 max estimated tokens) do
NOT assert exact compatibility with an embedding model until tokenizer verification
in STEP 12.8.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from chatbot.rag.collection_config import CANDIDATE_METADATA_DIR
from chatbot.rag.extraction_config import (
    CANDIDATE_REVIEW_DIR,
    EXTRACTION_MANIFEST_PATH,
    EXTRACTION_METADATA_DIR,
    PROCESSED_MEDICAL_DIR,
    RAW_MEDICAL_DIR,
    generate_extraction_output_filename,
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
    SUPPORTED_LANGUAGES,
    SourceConfigError,
    resolve_safe_path,
)


# ==========================================================
# DIRECTORY AND MANIFEST PATHS
# ==========================================================

CHUNKS_ROOT_DIR = MEDICAL_KB_DIR / "chunks"
CLEANED_CANDIDATE_REVIEW_DIR = PROCESSED_MEDICAL_DIR / "cleaned_candidate_review"
CHUNKS_CANDIDATE_REVIEW_DIR = CHUNKS_ROOT_DIR / "candidate_review"
CHUNKING_METADATA_DIR = CANDIDATE_METADATA_DIR / "chunking"
CHUNKING_MANIFEST_PATH = SOURCE_REGISTRY_DIR / "chunking_manifest.json"


# ==========================================================
# VERSIONING, LANGUAGES & PROVISIONAL CHUNK BOUNDS
# ==========================================================

CHUNKING_SCHEMA_VERSION = REGISTRY_SCHEMA_VERSION
CLEANING_CONFIG_VERSION = "nutricare-cleaner/1.0.0"
CHUNKING_ALGORITHM_VERSION = "nutricare-section-chunker/1.0.0"
TOKEN_ESTIMATOR_VERSION = "nutricare-offline-token-estimator/1.0.0"

TARGET_CHUNK_TOKENS_MIN = 180
TARGET_CHUNK_TOKENS = 200
TARGET_CHUNK_TOKENS_MAX = 220
MAX_CHUNK_TOKENS = 256
TARGET_OVERLAP_TOKENS = 30

MAX_CHUNKS_PER_DOCUMENT = 2_000
MAX_TOTAL_CHUNKS = 20_000
DEFAULT_NHS_REFRESH_DAYS = 7

HARD_MAX_CHUNK_TOKENS = 1024
HARD_MAX_CHUNKS_PER_DOCUMENT = 5_000
HARD_MAX_TOTAL_CHUNKS = 50_000
HARD_MAX_REFRESH_DAYS = 365

SUPPORTED_CHUNKING_LANGUAGES = SUPPORTED_LANGUAGES

_FORBIDDEN_PRODUCTION_DIRS = frozenset({
    "processed",
    "chunks",
    "indexes",
    "production",
    "approved",
    "raw",
    "sources",
    "extraction",
    "metadata",
})

_SAFE_STEM_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")


class ChunkingConfigError(ValueError):
    """Raised when chunking configuration, limits, or containment paths are unsafe."""


def generate_chunking_output_filename(source_id: str) -> str:
    """Return deterministic, traversal-free `<source_id>.json` output filename."""
    try:
        return generate_extraction_output_filename(source_id)
    except Exception as error:
        raise ChunkingConfigError(str(error)) from None


def resolve_cleaned_document_path(
    source_id: str,
    *,
    cleaned_dir: Path = CLEANED_CANDIDATE_REVIEW_DIR,
) -> Path:
    """Safely resolve `cleaned_candidate_review/<source_id>.json` inside authorized dir."""
    fname = generate_chunking_output_filename(source_id)
    try:
        return resolve_safe_path(fname, allowed_root=cleaned_dir, allow_absolute=False)
    except SourceConfigError as error:
        raise ChunkingConfigError(str(error)) from None


def resolve_chunk_output_path(
    source_id: str,
    *,
    chunks_candidate_review_dir: Path = CHUNKS_CANDIDATE_REVIEW_DIR,
) -> Path:
    """Safely resolve `chunks/candidate_review/<source_id>.json` inside authorized dir."""
    fname = generate_chunking_output_filename(source_id)
    try:
        return resolve_safe_path(
            fname,
            allowed_root=chunks_candidate_review_dir,
            allow_absolute=False,
        )
    except SourceConfigError as error:
        raise ChunkingConfigError(str(error)) from None


def resolve_chunking_metadata_path(
    source_id: str,
    *,
    chunking_metadata_dir: Path = CHUNKING_METADATA_DIR,
) -> Path:
    """Safely resolve `metadata/chunking/<source_id>.json` inside authorized dir."""
    fname = generate_chunking_output_filename(source_id)
    try:
        return resolve_safe_path(
            fname,
            allowed_root=chunking_metadata_dir,
            allow_absolute=False,
        )
    except SourceConfigError as error:
        raise ChunkingConfigError(str(error)) from None


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Immutable, fail-closed configuration for medical cleaning and chunking."""

    base_dir: Path = BASE_DIR
    medical_kb_dir: Path = MEDICAL_KB_DIR
    raw_dir: Path = RAW_MEDICAL_DIR
    metadata_dir: Path = CANDIDATE_METADATA_DIR
    processed_dir: Path = PROCESSED_MEDICAL_DIR
    candidate_review_dir: Path = CANDIDATE_REVIEW_DIR
    cleaned_candidate_review_dir: Path = CLEANED_CANDIDATE_REVIEW_DIR
    chunks_root_dir: Path = CHUNKS_ROOT_DIR
    chunks_candidate_review_dir: Path = CHUNKS_CANDIDATE_REVIEW_DIR
    extraction_metadata_dir: Path = EXTRACTION_METADATA_DIR
    chunking_metadata_dir: Path = CHUNKING_METADATA_DIR
    source_registry_dir: Path = SOURCE_REGISTRY_DIR
    extraction_manifest_path: Path = EXTRACTION_MANIFEST_PATH
    chunking_manifest_path: Path = CHUNKING_MANIFEST_PATH
    schema_version: str = CHUNKING_SCHEMA_VERSION
    cleaning_version: str = CLEANING_CONFIG_VERSION
    chunking_version: str = CHUNKING_ALGORITHM_VERSION
    token_estimator_version: str = TOKEN_ESTIMATOR_VERSION
    target_chunk_tokens_min: int = TARGET_CHUNK_TOKENS_MIN
    target_chunk_tokens: int = TARGET_CHUNK_TOKENS
    target_chunk_tokens_max: int = TARGET_CHUNK_TOKENS_MAX
    max_chunk_tokens: int = MAX_CHUNK_TOKENS
    target_overlap_tokens: int = TARGET_OVERLAP_TOKENS
    max_chunks_per_document: int = MAX_CHUNKS_PER_DOCUMENT
    max_total_chunks: int = MAX_TOTAL_CHUNKS
    nhs_refresh_max_age_days: int = DEFAULT_NHS_REFRESH_DAYS
    supported_languages: tuple[str, ...] = SUPPORTED_CHUNKING_LANGUAGES
    fail_closed: bool = DEFAULT_FAIL_CLOSED
    require_cleaning_permission: bool = True
    require_freshness_check: bool = True
    require_source_attribution: bool = True
    require_warning_preservation: bool = True
    exclude_review_required_docs: bool = True
    allow_automatic_approval: bool = DEFAULT_INGESTION_ALLOWED
    patient_facing_allowed: bool = DEFAULT_PATIENT_FACING_ALLOWED
    clinical_use_allowed: bool = CLINICAL_USE_ALLOWED
    allow_model_downloads: bool = False
    allow_embeddings: bool = False
    allow_index_creation: bool = False

    def __post_init__(self) -> None:
        self._validate_versions_and_bounds()
        self._validate_safety_invariants()
        self._validate_directories()

    def _validate_versions_and_bounds(self) -> None:
        if not isinstance(self.schema_version, str) or self.schema_version != "1.0.0":
            raise ChunkingConfigError(f"Unsupported chunking schema version: {self.schema_version!r}")
        for label, val in (
            ("cleaning_version", self.cleaning_version),
            ("chunking_version", self.chunking_version),
            ("token_estimator_version", self.token_estimator_version),
        ):
            if not isinstance(val, str) or not val.strip():
                raise ChunkingConfigError(f"{label} cannot be empty.")

        int_ranges = (
            ("target_chunk_tokens_min", self.target_chunk_tokens_min, 32, HARD_MAX_CHUNK_TOKENS),
            ("target_chunk_tokens", self.target_chunk_tokens, 32, HARD_MAX_CHUNK_TOKENS),
            ("target_chunk_tokens_max", self.target_chunk_tokens_max, 32, HARD_MAX_CHUNK_TOKENS),
            ("max_chunk_tokens", self.max_chunk_tokens, 64, HARD_MAX_CHUNK_TOKENS),
            ("target_overlap_tokens", self.target_overlap_tokens, 0, HARD_MAX_CHUNK_TOKENS),
            ("max_chunks_per_document", self.max_chunks_per_document, 1, HARD_MAX_CHUNKS_PER_DOCUMENT),
            ("max_total_chunks", self.max_total_chunks, 1, HARD_MAX_TOTAL_CHUNKS),
            ("nhs_refresh_max_age_days", self.nhs_refresh_max_age_days, 1, HARD_MAX_REFRESH_DAYS),
        )
        for name, value, low, high in int_ranges:
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ChunkingConfigError(f"Invalid {name}: {value!r}")

        if not (
            self.target_chunk_tokens_min <= self.target_chunk_tokens <= self.target_chunk_tokens_max
        ):
            raise ChunkingConfigError(
                "target_chunk_tokens must satisfy min <= target <= max."
            )
        if self.target_chunk_tokens_max > self.max_chunk_tokens:
            raise ChunkingConfigError(
                "target_chunk_tokens_max cannot exceed max_chunk_tokens."
            )
        if self.target_overlap_tokens >= self.target_chunk_tokens_min:
            raise ChunkingConfigError(
                "target_overlap_tokens must be strictly smaller than target_chunk_tokens_min."
            )
        if self.max_total_chunks < self.max_chunks_per_document:
            raise ChunkingConfigError(
                "max_total_chunks cannot be smaller than max_chunks_per_document."
            )
        if self.supported_languages != SUPPORTED_CHUNKING_LANGUAGES:
            raise ChunkingConfigError(
                f"supported_languages must match approved document languages {SUPPORTED_CHUNKING_LANGUAGES!r}."
            )

    def _validate_safety_invariants(self) -> None:
        must_be_true = (
            ("fail_closed", self.fail_closed),
            ("require_cleaning_permission", self.require_cleaning_permission),
            ("require_freshness_check", self.require_freshness_check),
            ("require_source_attribution", self.require_source_attribution),
            ("require_warning_preservation", self.require_warning_preservation),
            ("exclude_review_required_docs", self.exclude_review_required_docs),
        )
        for name, val in must_be_true:
            if val is not True:
                raise ChunkingConfigError(
                    f"Mandatory safety configuration '{name}' must remain True."
                )

        must_be_false = (
            ("allow_automatic_approval", self.allow_automatic_approval),
            ("patient_facing_allowed", self.patient_facing_allowed),
            ("clinical_use_allowed", self.clinical_use_allowed),
            ("allow_model_downloads", self.allow_model_downloads),
            ("allow_embeddings", self.allow_embeddings),
            ("allow_index_creation", self.allow_index_creation),
        )
        for name, val in must_be_false:
            if val is not False:
                raise ChunkingConfigError(
                    f"Mandatory safety configuration '{name}' must remain False."
                )

    def _validate_directories(self) -> None:
        kb_root = self.medical_kb_dir.resolve()
        for label, dpath in (
            ("raw_dir", self.raw_dir),
            ("metadata_dir", self.metadata_dir),
            ("processed_dir", self.processed_dir),
            ("candidate_review_dir", self.candidate_review_dir),
            ("cleaned_candidate_review_dir", self.cleaned_candidate_review_dir),
            ("chunks_root_dir", self.chunks_root_dir),
            ("chunks_candidate_review_dir", self.chunks_candidate_review_dir),
            ("extraction_metadata_dir", self.extraction_metadata_dir),
            ("chunking_metadata_dir", self.chunking_metadata_dir),
            ("source_registry_dir", self.source_registry_dir),
        ):
            try:
                resolve_safe_path(dpath, allowed_root=kb_root, allow_absolute=True)
            except SourceConfigError as error:
                raise ChunkingConfigError(f"Unsafe directory for {label}: {error}") from None

        try:
            cleaned_res = resolve_safe_path(
                self.cleaned_candidate_review_dir,
                allowed_root=self.processed_dir,
                allow_absolute=True,
            )
            chunks_res = resolve_safe_path(
                self.chunks_candidate_review_dir,
                allowed_root=self.chunks_root_dir,
                allow_absolute=True,
            )
            meta_res = resolve_safe_path(
                self.chunking_metadata_dir,
                allowed_root=self.metadata_dir,
                allow_absolute=True,
            )
        except SourceConfigError as error:
            raise ChunkingConfigError(f"Candidate-review directory containment failed: {error}") from None

        if (
            cleaned_res == self.processed_dir.resolve()
            or cleaned_res == self.candidate_review_dir.resolve()
            or cleaned_res.name.lower() in _FORBIDDEN_PRODUCTION_DIRS
        ):
            raise ChunkingConfigError(
                "cleaned_candidate_review_dir must be an isolated directory separate from extraction and production dirs."
            )
        if (
            chunks_res == self.chunks_root_dir.resolve()
            or chunks_res.name.lower() in _FORBIDDEN_PRODUCTION_DIRS
        ):
            raise ChunkingConfigError(
                "chunks_candidate_review_dir must be isolated from production chunks root."
            )
        if (
            meta_res == self.metadata_dir.resolve()
            or meta_res == self.extraction_metadata_dir.resolve()
            or meta_res.name.lower() in _FORBIDDEN_PRODUCTION_DIRS
        ):
            raise ChunkingConfigError(
                "chunking_metadata_dir must be isolated under metadata/chunking."
            )

        for label, json_path in (
            ("extraction_manifest_path", self.extraction_manifest_path),
            ("chunking_manifest_path", self.chunking_manifest_path),
        ):
            try:
                resolved = resolve_safe_path(
                    json_path,
                    allowed_root=self.source_registry_dir,
                    allow_absolute=True,
                )
            except SourceConfigError as error:
                raise ChunkingConfigError(f"Unsafe manifest path for {label}: {error}") from None
            if resolved.suffix.lower() != ".json":
                raise ChunkingConfigError(f"{label} must point to a .json file.")
