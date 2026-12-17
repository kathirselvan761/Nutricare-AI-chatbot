"""
NutriCare AI - Medical Text Cleaning & Section-Aware Chunking Schemas.

Strict, frozen Pydantic v2 schemas for cleaning operations, content preservation
validation, medical sections, offline token estimates, provenance-rich chunks,
quality evaluations, and chunking manifests.
"""

from __future__ import annotations

import re
from datetime import date
from types import MappingProxyType
from typing import Literal

from pydantic import Field, field_validator, model_validator

from chatbot.rag.chunking_config import CHUNKING_SCHEMA_VERSION
from chatbot.rag.extraction_schemas import ContentBlockType
from chatbot.rag.source_config import (
    SUPPORTED_LANGUAGES,
    SUPPORTED_MEDICAL_DOMAINS,
    SUPPORTED_SCHEMA_VERSIONS,
    SourceConfigError,
    validate_https_url,
)
from chatbot.rag.source_schemas import (
    LicenseStatus,
    MedicalDomain,
    PERMITTED_LICENSE_STATUSES,
    RegistryBaseSchema,
    SupportedLanguage,
    _parse_str_tuple,
    _parse_strict_date,
    _validate_non_empty_text,
    _validate_optional_text,
)


_ORG_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_SOURCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")
_BLOCK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,80}$")
_SECTION_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,96}$")
_CHUNK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{6,110}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

ChunkQualityStatus = Literal["PASS", "REVIEW_REQUIRED", "FAILED", "BLOCKED"]
FreshnessStatus = Literal["FRESH", "STALE", "NOT_SPECIFIED"]

CHUNK_QUALITY_STATUS_DEFINITIONS = MappingProxyType({
    "PASS": (
        "Technical cleaning, medical preservation, section assembly, provenance inheritance, "
        "freshness compliance, and provisional token checks passed cleanly. Does NOT imply "
        "human clinical approval or production eligibility."
    ),
    "REVIEW_REQUIRED": (
        "Candidate chunks were generated cleanly, but technical conditions require review "
        "(such as oversized indivisible tables/lists exceeding 256 estimated tokens or "
        "ambiguous section relationships)."
    ),
    "FAILED": (
        "Technical cleaning, content preservation, hash verification, or chunk structural "
        "validation failed; affected artifacts were excluded."
    ),
    "BLOCKED": (
        "Document processing was refused fail-closed due to unresolved upstream quality "
        "(e.g., REVIEW_REQUIRED extraction), missing permissions, stale license refresh window, "
        "or unverified source status."
    ),
})


def _to_tuple(value: object) -> tuple:
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    raise ValueError("Expected a list or tuple.")


def _validate_sha256_str(value: object, field_name: str) -> str:
    trimmed = _validate_non_empty_text(value, field_name)
    if not re.fullmatch(r"^[0-9a-fA-F]{64}$", trimmed):
        raise ValueError(f"{field_name} must be a 64-character hex digest.")
    return trimmed.lower()


# ==========================================================
# 1. TEXT CLEANING AND PRESERVATION SCHEMAS
# ==========================================================

class CleaningOperation(RegistryBaseSchema):
    """Audit record describing one conservative cleaning transformation."""

    operation_name: str
    block_id: str
    description: str
    chars_before: int = Field(ge=0)
    chars_after: int = Field(ge=0)
    changed: bool

    @field_validator("operation_name", "block_id", "description")
    @classmethod
    def validate_texts(cls, value: str, info) -> str:
        return _validate_non_empty_text(value, info.field_name)


class CleaningRequest(RegistryBaseSchema):
    """Explicit offline cleaning request bound to a verified extracted document hash."""

    source_id: str
    extracted_document_sha256: str

    @field_validator("source_id")
    @classmethod
    def validate_sid(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "source_id")
        if not _SOURCE_ID_RE.fullmatch(trimmed):
            raise ValueError("Invalid source_id format.")
        return trimmed

    @field_validator("extracted_document_sha256")
    @classmethod
    def validate_sha(cls, value: str) -> str:
        return _validate_sha256_str(value, "extracted_document_sha256")


class CleanedContentBlock(RegistryBaseSchema):
    """Cleaned content block preserving original extracted text for auditability."""

    block_id: str
    block_type: ContentBlockType
    block_order: int = Field(ge=0)
    heading_hierarchy: tuple[str, ...] = ()
    source_location: str
    original_text: str
    cleaned_text: str
    cleaned_items: tuple[str, ...] = ()
    nesting_depths: tuple[int, ...] = ()
    cleaned_headers: tuple[str, ...] = ()
    cleaned_rows: tuple[tuple[str, ...], ...] = ()
    caption: str | None = None
    complex_structure_flag: bool = False
    severity_hint: str | None = None
    citation_index: str | None = None
    heading_level: int | None = Field(default=None, ge=1, le=6)
    operations: tuple[CleaningOperation, ...] = ()
    changed: bool = False

    @field_validator("block_id")
    @classmethod
    def validate_bid(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "block_id")
        if not _BLOCK_ID_RE.fullmatch(trimmed):
            raise ValueError("Invalid block_id format.")
        return trimmed

    @field_validator("source_location", "original_text", "cleaned_text")
    @classmethod
    def validate_req_str(cls, value: str, info) -> str:
        return _validate_non_empty_text(value, info.field_name)

    @field_validator("heading_hierarchy", "cleaned_items", mode="before")
    @classmethod
    def validate_str_tuples(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @field_validator("cleaned_headers", mode="before")
    @classmethod
    def validate_hdr_tuple(cls, value: object) -> tuple[str, ...]:
        raw = _to_tuple(value)
        res: list[str] = []
        for item in raw:
            if not isinstance(item, str):
                raise ValueError("Table headers must be strings.")
            res.append(item)
        return tuple(res)

    @field_validator("cleaned_rows", mode="before")
    @classmethod
    def validate_row_tuples(cls, value: object) -> tuple[tuple[str, ...], ...]:
        raw = _to_tuple(value)
        out: list[tuple[str, ...]] = []
        for r in raw:
            rt = _to_tuple(r)
            out.append(tuple(str(c) for c in rt))
        return tuple(out)

    @field_validator("nesting_depths", mode="before")
    @classmethod
    def validate_depths(cls, value: object) -> tuple[int, ...]:
        raw = _to_tuple(value)
        out: list[int] = []
        for item in raw:
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ValueError("nesting_depths must contain non-negative integers.")
            out.append(item)
        return tuple(out)

    @field_validator("operations", mode="before")
    @classmethod
    def validate_ops(cls, value: object) -> tuple[CleaningOperation, ...]:
        raw = _to_tuple(value)
        return tuple(
            op if isinstance(op, CleaningOperation) else CleaningOperation.model_validate(op)
            for op in raw
        )

    @field_validator("caption", "severity_hint", "citation_index")
    @classmethod
    def validate_opts(cls, value: str | None, info) -> str | None:
        return _validate_optional_text(value, info.field_name)


class TextPreservationResult(RegistryBaseSchema):
    """Deterministic lexical preservation check comparing extracted vs cleaned text."""

    source_id: str
    passed: bool
    checks: tuple[tuple[str, bool], ...] = ()
    flags: tuple[str, ...] = ()
    missing_numbers_or_units: tuple[str, ...] = ()
    missing_negations: tuple[str, ...] = ()
    missing_warnings: tuple[str, ...] = ()
    tamil_script_preserved: bool = True
    block_count_matched: bool = True

    @field_validator(
        "flags",
        "missing_numbers_or_units",
        "missing_negations",
        "missing_warnings",
        mode="before",
    )
    @classmethod
    def validate_lists(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)


class CleaningResult(RegistryBaseSchema):
    """Complete audited cleaning output for one candidate document."""

    schema_version: str = CHUNKING_SCHEMA_VERSION
    source_id: str
    organization_id: str
    document_title: str
    raw_file_sha256: str
    extracted_document_sha256: str
    cleaning_version: str
    cleaned_timestamp: str
    cleaned_blocks: tuple[CleanedContentBlock, ...]
    operations: tuple[CleaningOperation, ...] = ()
    preservation_result: TextPreservationResult
    requires_review: bool = False
    cleaning_warnings: tuple[str, ...] = ()
    clinical_review_status: Literal["PENDING", "IN_REVIEW", "REJECTED"] = "PENDING"
    ingestion_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False

    @field_validator("schema_version")
    @classmethod
    def validate_ver(cls, value: str) -> str:
        if value not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"Unsupported schema_version: {value!r}")
        return value

    @field_validator("raw_file_sha256", "extracted_document_sha256")
    @classmethod
    def validate_hashes(cls, value: str, info) -> str:
        return _validate_sha256_str(value, info.field_name)

    @field_validator("cleaned_blocks", mode="before")
    @classmethod
    def validate_cblocks(cls, value: object) -> tuple[CleanedContentBlock, ...]:
        raw = _to_tuple(value)
        return tuple(
            b if isinstance(b, CleanedContentBlock) else CleanedContentBlock.model_validate(b)
            for b in raw
        )

    @field_validator("operations", mode="before")
    @classmethod
    def validate_ops(cls, value: object) -> tuple[CleaningOperation, ...]:
        raw = _to_tuple(value)
        return tuple(
            o if isinstance(o, CleaningOperation) else CleaningOperation.model_validate(o)
            for o in raw
        )

    @field_validator("cleaning_warnings", mode="before")
    @classmethod
    def validate_warns(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @field_validator("ingestion_allowed", "patient_facing_allowed", mode="before")
    @classmethod
    def reject_true(cls, value: object) -> bool:
        if value is not False:
            raise ValueError("Cleaned candidate document cannot allow ingestion or patient use.")
        return False


# ==========================================================
# 2. SECTION, TOKEN ESTIMATE & CHUNK SCHEMAS
# ==========================================================

class MedicalSection(RegistryBaseSchema):
    """Structured document section grouping coherent headings, prose, lists, tables, and warnings."""

    section_id: str
    source_id: str
    section_order: int = Field(ge=0)
    document_title: str
    parent_heading: str | None = None
    section_heading: str | None = None
    heading_path: tuple[str, ...]
    block_ids: tuple[str, ...]
    blocks: tuple[CleanedContentBlock, ...]
    warning_block_ids: tuple[str, ...] = ()
    footnote_block_ids: tuple[str, ...] = ()
    has_table: bool = False
    has_warning: bool = False
    ambiguous_relationship: bool = False
    review_notes: tuple[str, ...] = ()

    @field_validator("section_id")
    @classmethod
    def validate_sec_id(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "section_id")
        if not _SECTION_ID_RE.fullmatch(trimmed):
            raise ValueError("Invalid section_id format.")
        return trimmed

    @field_validator("heading_path", "block_ids", "warning_block_ids", "footnote_block_ids", "review_notes", mode="before")
    @classmethod
    def validate_str_lists(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @field_validator("blocks", mode="before")
    @classmethod
    def validate_sec_blocks(cls, value: object) -> tuple[CleanedContentBlock, ...]:
        raw = _to_tuple(value)
        return tuple(
            b if isinstance(b, CleanedContentBlock) else CleanedContentBlock.model_validate(b)
            for b in raw
        )

    @model_validator(mode="after")
    def validate_nonempty_section(self) -> MedicalSection:
        if not self.block_ids or not self.blocks:
            raise ValueError("MedicalSection must contain at least one content block.")
        return self


class TokenEstimationResult(RegistryBaseSchema):
    """Conservative offline token count estimate (never conflated with exact model tokenizer)."""

    text_char_count: int = Field(ge=0)
    word_count: int = Field(ge=0)
    non_ascii_char_count: int = Field(ge=0)
    unicode_script_detected: str
    numeric_symbol_count: int = Field(ge=0)
    estimated_token_count: int = Field(ge=0)
    estimation_method: str
    estimator_version: str
    is_exact_model_tokenizer: Literal[False] = False
    calibration_note: str

    @field_validator("is_exact_model_tokenizer", mode="before")
    @classmethod
    def reject_exact(cls, value: object) -> bool:
        if value is not False:
            raise ValueError(
                "Offline token estimator must report is_exact_model_tokenizer=False until STEP 12.8."
            )
        return False


class ChunkingRequest(RegistryBaseSchema):
    """Request to chunk a single cleaned, preservation-validated document."""

    source_id: str
    raw_file_sha256: str
    extracted_document_sha256: str

    @field_validator("raw_file_sha256", "extracted_document_sha256")
    @classmethod
    def validate_hashes(cls, value: str, info) -> str:
        return _validate_sha256_str(value, info.field_name)


class OverlapMetadata(RegistryBaseSchema):
    """Explicit overlap metadata connecting consecutive intra-section chunks."""

    has_leading_overlap: bool = False
    overlap_source_chunk_id: str | None = None
    overlap_estimated_tokens: int = Field(default=0, ge=0)
    overlap_preview: str | None = None


class ChunkSourceProvenance(RegistryBaseSchema):
    """Document-level source traceability attached to chunk metadata packages."""

    source_id: str
    organization_id: str
    document_title: str
    source_url: str
    official_document_url: str
    document_version: str | None = None
    publication_date: date | None = None
    last_updated_date: date | None = None
    language: SupportedLanguage
    medical_domains: tuple[MedicalDomain, ...]
    target_audience: str
    geographic_scope: str
    raw_file_sha256: str
    extracted_document_sha256: str

    @field_validator("publication_date", "last_updated_date", mode="before")
    @classmethod
    def validate_dates(cls, value: object) -> date | None:
        return _parse_strict_date(value)

    @field_validator("source_url", "official_document_url")
    @classmethod
    def validate_urls(cls, value: str, info) -> str:
        try:
            return validate_https_url(value, field_name=info.field_name)
        except SourceConfigError as error:
            raise ValueError(str(error)) from None

    @field_validator("medical_domains", mode="before")
    @classmethod
    def validate_domains(cls, value: object) -> tuple[str, ...]:
        domains = _parse_str_tuple(value, min_items=1, unique=True)
        for domain in domains:
            if domain not in SUPPORTED_MEDICAL_DOMAINS:
                raise ValueError(f"Unsupported medical domain: {domain}")
        return domains

    @field_validator("raw_file_sha256", "extracted_document_sha256")
    @classmethod
    def validate_hashes(cls, value: str, info) -> str:
        return _validate_sha256_str(value, info.field_name)


class ChunkPermissionMetadata(RegistryBaseSchema):
    """Permission, attribution, freshness, and safety matrix inherited from parent document."""

    license_status: LicenseStatus
    license_reference: str | None = None
    attribution_requirements: str | None = None
    usage_restrictions: tuple[str, ...] = ()
    refresh_requirements: str | None = None
    freshness_status: FreshnessStatus
    cleaning_permitted: bool = False
    chunking_permitted: bool = False
    candidate_review_storage_permitted: bool = False
    rag_processing_permitted: bool = False
    ingestion_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False
    clinical_use_allowed: Literal[False] = False

    @field_validator("usage_restrictions", mode="before")
    @classmethod
    def validate_res(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @field_validator("ingestion_allowed", "patient_facing_allowed", "clinical_use_allowed", mode="before")
    @classmethod
    def enforce_false(cls, value: object) -> bool:
        if value is not False:
            raise ValueError("Chunk permissions cannot enable ingestion, patient facing, or clinical use.")
        return False

    @model_validator(mode="after")
    def validate_gate(self) -> ChunkPermissionMetadata:
        if self.chunking_permitted:
            if (
                self.license_status not in PERMITTED_LICENSE_STATUSES
                or not self.license_reference
                or not self.cleaning_permitted
                or not self.candidate_review_storage_permitted
                or self.freshness_status == "STALE"
            ):
                raise ValueError(
                    "chunking_permitted requires verified license, cleaning permission, "
                    "candidate storage permission, and non-stale freshness status."
                )
        return self


class MedicalTextChunk(RegistryBaseSchema):
    """Immutable candidate-review medical text chunk preserving full provenance & governance."""

    chunk_id: str
    source_id: str
    organization_id: str
    document_title: str
    source_url: str
    official_document_url: str
    document_version: str | None = None
    publication_date: date | None = None
    last_updated_date: date | None = None
    language: SupportedLanguage
    medical_domains: tuple[MedicalDomain, ...]
    target_audience: str
    geographic_scope: str
    section_id: str
    heading_path: tuple[str, ...]
    chunk_index: int = Field(ge=0)
    original_block_ids: tuple[str, ...]
    original_source_locations: tuple[str, ...]
    chunk_text: str
    character_count: int = Field(ge=1)
    word_count: int = Field(ge=1)
    estimated_token_count: int = Field(ge=1)
    token_count_method: str
    overlap_metadata: OverlapMetadata = Field(default_factory=OverlapMetadata)
    warning_context: tuple[str, ...] = ()
    license_status: LicenseStatus
    license_reference: str | None = None
    attribution_requirements: str | None = None
    usage_restrictions: tuple[str, ...] = ()
    refresh_requirements: str | None = None
    raw_file_sha256: str
    extracted_document_sha256: str
    chunk_sha256: str
    cleaning_version: str
    chunking_version: str
    quality_status: ChunkQualityStatus
    clinical_review_status: Literal["PENDING", "IN_REVIEW", "REJECTED"] = "PENDING"
    ingestion_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False
    clinical_use_allowed: Literal[False] = False

    @field_validator("chunk_id")
    @classmethod
    def validate_cid(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "chunk_id")
        if not _CHUNK_ID_RE.fullmatch(trimmed):
            raise ValueError("Invalid chunk_id format.")
        return trimmed

    @field_validator("source_id")
    @classmethod
    def validate_sid(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "source_id")
        if not _SOURCE_ID_RE.fullmatch(trimmed):
            raise ValueError("Invalid source_id format.")
        return trimmed

    @field_validator("organization_id")
    @classmethod
    def validate_oid(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "organization_id")
        if not _ORG_ID_RE.fullmatch(trimmed):
            raise ValueError("Invalid organization_id format.")
        return trimmed

    @field_validator("section_id")
    @classmethod
    def validate_sec(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "section_id")
        if not _SECTION_ID_RE.fullmatch(trimmed):
            raise ValueError("Invalid section_id format.")
        return trimmed

    @field_validator("source_url", "official_document_url")
    @classmethod
    def validate_urls(cls, value: str, info) -> str:
        try:
            return validate_https_url(value, field_name=info.field_name)
        except SourceConfigError as error:
            raise ValueError(str(error)) from None

    @field_validator("publication_date", "last_updated_date", mode="before")
    @classmethod
    def validate_dates(cls, value: object) -> date | None:
        return _parse_strict_date(value)

    @field_validator("language")
    @classmethod
    def validate_lang(cls, value: str) -> str:
        if value not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language: {value!r}")
        return value

    @field_validator("medical_domains", mode="before")
    @classmethod
    def validate_domains(cls, value: object) -> tuple[str, ...]:
        domains = _parse_str_tuple(value, min_items=1, unique=True)
        for domain in domains:
            if domain not in SUPPORTED_MEDICAL_DOMAINS:
                raise ValueError(f"Unsupported medical domain: {domain}")
        return domains

    @field_validator(
        "heading_path",
        "original_block_ids",
        "original_source_locations",
        "warning_context",
        "usage_restrictions",
        mode="before",
    )
    @classmethod
    def validate_str_lists(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @field_validator(
        "document_title",
        "target_audience",
        "geographic_scope",
        "chunk_text",
        "token_count_method",
        "cleaning_version",
        "chunking_version",
    )
    @classmethod
    def validate_non_empty(cls, value: str, info) -> str:
        return _validate_non_empty_text(value, info.field_name)

    @field_validator("raw_file_sha256", "extracted_document_sha256", "chunk_sha256")
    @classmethod
    def validate_sha(cls, value: str, info) -> str:
        return _validate_sha256_str(value, info.field_name)

    @field_validator("ingestion_allowed", "patient_facing_allowed", "clinical_use_allowed", mode="before")
    @classmethod
    def forbid_unsafe_flags(cls, value: object) -> bool:
        if value is not False:
            raise ValueError("MedicalTextChunk cannot allow ingestion, patient facing, or clinical use.")
        return False

    @model_validator(mode="after")
    def validate_block_refs(self) -> MedicalTextChunk:
        if not self.original_block_ids or not self.original_source_locations:
            raise ValueError("MedicalTextChunk must trace to non-empty original_block_ids and locations.")
        return self


# ==========================================================
# 3. VALIDATION, INVENTORY & MANIFEST SCHEMAS
# ==========================================================

class ChunkQualityResult(RegistryBaseSchema):
    """Document-level chunk validation summary & coverage verification."""

    source_id: str
    quality_status: ChunkQualityStatus
    checks: tuple[tuple[str, bool], ...] = ()
    warnings: tuple[str, ...] = ()
    failure_reasons: tuple[str, ...] = ()
    total_chunks: int = Field(ge=0)
    unique_chunks: int = Field(ge=0)
    duplicate_chunks: int = Field(ge=0)
    oversized_chunks: int = Field(ge=0)
    original_block_count: int = Field(ge=0)
    covered_block_count: int = Field(ge=0)
    excluded_block_ids: tuple[str, ...] = ()
    source_coverage_ratio: float = Field(ge=0.0, le=1.0)
    is_technically_valid: bool
    clinical_approval_granted: Literal[False] = False
    ingestion_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False

    @field_validator("warnings", "failure_reasons", "excluded_block_ids", mode="before")
    @classmethod
    def validate_lists(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @model_validator(mode="after")
    def validate_consistency(self) -> ChunkQualityResult:
        if self.quality_status == "PASS" and self.failure_reasons:
            raise ValueError("PASS chunk quality result cannot carry failure_reasons.")
        if self.quality_status in ("FAILED", "BLOCKED") and self.is_technically_valid:
            raise ValueError("FAILED/BLOCKED chunk quality result cannot mark is_technically_valid=True.")
        return self


class ChunkingFailure(RegistryBaseSchema):
    """Recorded failure or exclusion entry for blocked/review-required/failed docs."""

    source_id: str
    organization_id: str
    document_title: str
    quality_status: Literal["FAILED", "BLOCKED", "REVIEW_REQUIRED"]
    reasons: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    recorded_at_utc: str

    @field_validator("reasons", mode="before")
    @classmethod
    def validate_reasons(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=1, unique=False)

    @field_validator("warnings", mode="before")
    @classmethod
    def validate_warnings(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)


class DocumentChunkInventoryEntry(RegistryBaseSchema):
    """Per-document metrics row persisted inside chunking_manifest.json."""

    source_id: str
    organization_id: str
    document_title: str
    original_extraction_quality_status: str
    final_technical_quality_status: ChunkQualityStatus
    cleaning_permission: str
    source_freshness_status: FreshnessStatus
    original_content_block_count: int = Field(ge=0)
    cleaned_content_block_count: int = Field(ge=0)
    medical_section_count: int = Field(ge=0)
    chunk_count: int = Field(ge=0)
    min_estimated_tokens: int = Field(ge=0)
    avg_estimated_tokens: float = Field(ge=0.0)
    max_estimated_tokens: int = Field(ge=0)
    oversized_chunk_count: int = Field(ge=0)
    source_coverage_ratio: float = Field(ge=0.0, le=1.0)
    excluded_block_count: int = Field(ge=0)
    clinical_review_status: Literal["PENDING", "IN_REVIEW", "REJECTED"] = "PENDING"
    ingestion_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False
    output_filename: str | None = None
    warnings: tuple[str, ...] = ()
    exclusion_or_failure_reasons: tuple[str, ...] = ()

    @field_validator("warnings", "exclusion_or_failure_reasons", mode="before")
    @classmethod
    def validate_tuples(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)


class ChunkingSummary(RegistryBaseSchema):
    """Quantitative and safety metrics summarizing STEP 12.7 execution."""

    documents_inspected: int = Field(ge=0)
    documents_permitted: int = Field(ge=0)
    documents_cleaned: int = Field(ge=0)
    documents_chunked: int = Field(ge=0)
    documents_blocked: int = Field(ge=0)
    documents_requiring_review: int = Field(ge=0)
    documents_failed: int = Field(ge=0)
    total_original_content_blocks: int = Field(ge=0)
    total_cleaned_content_blocks: int = Field(ge=0)
    total_sections: int = Field(ge=0)
    total_chunks: int = Field(ge=0)
    unique_chunks: int = Field(ge=0)
    duplicate_chunks_detected: int = Field(ge=0)
    oversized_chunks: int = Field(ge=0)
    min_estimated_token_count: int = Field(ge=0)
    avg_estimated_token_count: float = Field(ge=0.0)
    max_estimated_token_count: int = Field(ge=0)
    overall_source_coverage_ratio: float = Field(ge=0.0, le=1.0)
    total_excluded_blocks_in_chunked_docs: int = Field(ge=0)
    represented_medical_domains: tuple[str, ...] = ()
    pending_clinical_reviews: int = Field(ge=0)
    approved_clinical_reviews: int = Field(ge=0)
    production_eligible_documents: int = Field(ge=0)
    production_eligible_chunks: int = Field(ge=0)
    clinical_use_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False

    @field_validator("represented_medical_domains", mode="before")
    @classmethod
    def validate_rep_domains(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=True)


class ChunkingManifest(RegistryBaseSchema):
    """Top-level manifest persisted to knowledge_base/medical/sources/chunking_manifest.json."""

    schema_version: str = CHUNKING_SCHEMA_VERSION
    generated_at_utc: str
    cleaning_version: str
    chunking_version: str
    token_estimator_version: str
    exact_embedding_tokenizer_verified: Literal[False] = False
    cleaned_candidate_review_dir: str
    chunks_candidate_review_dir: str
    chunking_metadata_dir: str
    quality_status_definitions: dict[str, str]
    summary: ChunkingSummary
    inventory: tuple[DocumentChunkInventoryEntry, ...] = ()
    failures_and_exclusions: tuple[ChunkingFailure, ...] = ()

    @field_validator("schema_version")
    @classmethod
    def validate_ver(cls, value: str) -> str:
        if value not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"Unsupported schema_version: {value!r}")
        return value

    @field_validator("exact_embedding_tokenizer_verified", mode="before")
    @classmethod
    def must_be_false(cls, value: object) -> bool:
        if value is not False:
            raise ValueError("exact_embedding_tokenizer_verified must remain False in STEP 12.7.")
        return False

    @field_validator("inventory", "failures_and_exclusions", mode="before")
    @classmethod
    def validate_lists(cls, value: object) -> tuple:
        return _to_tuple(value)
