"""
NutriCare AI - Medical Document Extraction Schemas.

Strict, immutable Pydantic v2 schemas for extraction requests, source
provenance, extraction permissions, typed structured content blocks, quality
validation results, extracted candidate-review documents, and extraction manifests.
"""

from __future__ import annotations

import re
from datetime import date
from types import MappingProxyType
from typing import Any, Literal, Union

from pydantic import Field, field_validator, model_validator

from chatbot.rag.collection_schemas import CollectionDocumentFormat
from chatbot.rag.extraction_config import EXTRACTION_SCHEMA_VERSION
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
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_BLOCK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,80}$")

ContentBlockType = Literal[
    "title",
    "heading",
    "paragraph",
    "ordered_list",
    "unordered_list",
    "table",
    "warning",
    "note",
    "reference",
    "footnote",
]

ExtractionQualityStatus = Literal[
    "PASS",
    "REVIEW_REQUIRED",
    "FAILED",
    "BLOCKED",
]

ExtractionMethod = Literal[
    "html_beautifulsoup",
    "pdf_pymupdf",
    "text_utf8",
    "markdown_utf8",
]

QUALITY_STATUS_DEFINITIONS = MappingProxyType({
    "PASS": (
        "Technical extraction checks passed cleanly (title present, main content "
        "present, provenance and license restrictions preserved, raw SHA256 matches). "
        "Does NOT indicate human clinical approval or production ingestion eligibility."
    ),
    "REVIEW_REQUIRED": (
        "Structured content was extracted, but technical or metadata alerts require "
        "human inspection (for example missing publication date or version, hub-style "
        "link structure, uncertain PDF reading order, complex tables, scanned pages, "
        "or short license refresh window)."
    ),
    "FAILED": (
        "Technical extraction could not produce valid structured content (for example "
        "missing title, empty content, JS shell only, encoding failure, corrupted "
        "file, SHA256 mismatch, or resource limit exceeded)."
    ),
    "BLOCKED": (
        "Processing was refused prior to extraction because policy, organization, "
        "license, text_extraction_permitted, attribution, or path containment checks "
        "failed."
    ),
})


def _to_tuple(value: object) -> tuple:
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    raise ValueError("Expected a list or tuple.")


def _validate_sha256(value: str) -> str:
    trimmed = _validate_non_empty_text(value, "raw_file_sha256")
    if not _SHA256_RE.fullmatch(trimmed):
        raise ValueError("raw_file_sha256 must be a 64-character hex digest.")
    return trimmed.lower()


# ==========================================================
# REQUEST, PROVENANCE AND PERMISSION SCHEMAS
# ==========================================================

class ExtractionRequest(RegistryBaseSchema):
    """Explicit offline extraction request for a registered local document."""

    source_id: str
    force_reextract: bool = False

    @field_validator("source_id")
    @classmethod
    def validate_sid(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "source_id")
        if not _SOURCE_ID_RE.fullmatch(trimmed):
            raise ValueError("Invalid source_id format.")
        return trimmed


class SourceProvenance(RegistryBaseSchema):
    """Immutable bibliographic and file provenance for an extracted document."""

    source_id: str
    organization_id: str
    document_title: str
    source_url: str
    official_document_url: str
    publication_date: date | None = None
    last_updated_date: date | None = None
    document_version: str | None = None
    language: SupportedLanguage
    medical_domains: tuple[MedicalDomain, ...]
    target_audience: str
    geographic_scope: str
    raw_file_path: str
    raw_file_sha256: str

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

    @field_validator(
        "document_title",
        "target_audience",
        "geographic_scope",
        "raw_file_path",
    )
    @classmethod
    def validate_req_str(cls, value: str, info) -> str:
        return _validate_non_empty_text(value, info.field_name)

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

    @field_validator("document_version")
    @classmethod
    def validate_ver(cls, value: str | None) -> str | None:
        return _validate_optional_text(value, "document_version")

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

    @field_validator("raw_file_sha256")
    @classmethod
    def validate_hash(cls, value: str) -> str:
        return _validate_sha256(value)

    @model_validator(mode="after")
    def validate_chronology(self) -> SourceProvenance:
        if self.publication_date and self.last_updated_date:
            if self.last_updated_date < self.publication_date:
                raise ValueError("last_updated_date cannot precede publication_date.")
        return self


class DocumentPermissionMetadata(RegistryBaseSchema):
    """Explicit separation between download, local extraction, and production RAG rights."""

    license_status: LicenseStatus
    license_reference: str | None = None
    attribution_required: bool = True
    attribution_text: str | None = None
    usage_restrictions: tuple[str, ...] = ()
    refresh_requirements: str | None = None
    local_download_permitted: bool = False
    local_storage_permitted: bool = False
    text_extraction_permitted: bool = False
    candidate_review_processing_permitted: bool = False
    rag_processing_permitted: bool = False
    commercial_use_allowed: bool | None = None
    ingestion_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False

    @field_validator("license_reference", "attribution_text", "refresh_requirements")
    @classmethod
    def validate_opt_texts(cls, value: str | None, info) -> str | None:
        return _validate_optional_text(value, info.field_name)

    @field_validator("usage_restrictions", mode="before")
    @classmethod
    def validate_restrictions(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @model_validator(mode="after")
    def validate_consistency(self) -> DocumentPermissionMetadata:
        if self.candidate_review_processing_permitted:
            if (
                self.license_status not in PERMITTED_LICENSE_STATUSES
                or not self.license_reference
                or not self.local_storage_permitted
                or not self.text_extraction_permitted
            ):
                raise ValueError(
                    "candidate_review_processing_permitted requires verified license, "
                    "reference, local_storage_permitted, and text_extraction_permitted."
                )
            if self.attribution_required and not self.attribution_text:
                raise ValueError(
                    "attribution_text is required when attribution_required is True."
                )
        return self


# ==========================================================
# STRUCTURED CONTENT BLOCK SCHEMAS
# ==========================================================

class ContentBlock(RegistryBaseSchema):
    """Base schema for an ordered, provenance-tagged extracted content block."""

    block_id: str
    block_type: ContentBlockType
    block_order: int = Field(ge=0)
    heading_hierarchy: tuple[str, ...] = ()
    source_location: str
    original_text: str
    structural_metadata: dict[str, str | int | float | bool | None] = Field(
        default_factory=dict
    )

    @field_validator("block_id")
    @classmethod
    def validate_block_id(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "block_id")
        if not _BLOCK_ID_RE.fullmatch(trimmed):
            raise ValueError("Invalid block_id format.")
        return trimmed

    @field_validator("heading_hierarchy", mode="before")
    @classmethod
    def validate_headings(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @field_validator("source_location", "original_text")
    @classmethod
    def validate_non_empty_content(cls, value: str, info) -> str:
        return _validate_non_empty_text(value, info.field_name)


class HeadingBlock(ContentBlock):
    """Structured document title or section heading block."""

    block_type: Literal["title", "heading"] = "heading"
    heading_level: int = Field(ge=1, le=6)


class ParagraphBlock(ContentBlock):
    """Structured medical prose paragraph block."""

    block_type: Literal["paragraph"] = "paragraph"


class ListBlock(ContentBlock):
    """Structured ordered or unordered list block preserving item sequence."""

    block_type: Literal["ordered_list", "unordered_list"]
    items: tuple[str, ...]
    nesting_depths: tuple[int, ...] = ()

    @field_validator("items", mode="before")
    @classmethod
    def validate_items(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=1, unique=False)

    @field_validator("nesting_depths", mode="before")
    @classmethod
    def validate_depths(cls, value: object) -> tuple[int, ...]:
        raw = _to_tuple(value)
        result: list[int] = []
        for depth in raw:
            if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
                raise ValueError("nesting_depths must contain non-negative ints.")
            result.append(depth)
        return tuple(result)

    @model_validator(mode="after")
    def validate_depth_len(self) -> ListBlock:
        if self.nesting_depths and len(self.nesting_depths) != len(self.items):
            raise ValueError("nesting_depths length must match items length.")
        return self


class TableBlock(ContentBlock):
    """Structured nutrition/clinical table preserving headers and cells."""

    block_type: Literal["table"] = "table"
    headers: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()
    caption: str | None = None
    complex_structure_flag: bool = False

    @field_validator("headers", mode="before")
    @classmethod
    def validate_headers(cls, value: object) -> tuple[str, ...]:
        raw = _to_tuple(value)
        cleaned: list[str] = []
        for item in raw:
            if not isinstance(item, str):
                raise ValueError("Table headers must be strings.")
            cleaned.append(item.strip())
        return tuple(cleaned)

    @field_validator("rows", mode="before")
    @classmethod
    def validate_rows(cls, value: object) -> tuple[tuple[str, ...], ...]:
        raw_rows = _to_tuple(value)
        parsed: list[tuple[str, ...]] = []
        for row in raw_rows:
            row_tuple = _to_tuple(row)
            cells: list[str] = []
            for cell in row_tuple:
                if not isinstance(cell, str):
                    raise ValueError("Table cells must be strings.")
                cells.append(cell.strip())
            parsed.append(tuple(cells))
        return tuple(parsed)

    @field_validator("caption")
    @classmethod
    def validate_caption(cls, value: str | None) -> str | None:
        return _validate_optional_text(value, "caption")

    @model_validator(mode="after")
    def validate_non_empty_table(self) -> TableBlock:
        if not self.headers and not self.rows:
            raise ValueError("TableBlock must include headers or rows.")
        return self


class WarningBlock(ContentBlock):
    """Structured medical warning, caution, contraindication, or editorial note."""

    block_type: Literal["warning", "note"] = "warning"
    severity_hint: str | None = None

    @field_validator("severity_hint")
    @classmethod
    def validate_sev(cls, value: str | None) -> str | None:
        return _validate_optional_text(value, "severity_hint")


class ReferenceBlock(ContentBlock):
    """Structured citation reference or medical footnote block."""

    block_type: Literal["reference", "footnote"] = "reference"
    citation_index: str | None = None

    @field_validator("citation_index")
    @classmethod
    def validate_ci(cls, value: str | None) -> str | None:
        return _validate_optional_text(value, "citation_index")


StructuredContentBlock = Union[
    HeadingBlock,
    ParagraphBlock,
    ListBlock,
    TableBlock,
    WarningBlock,
    ReferenceBlock,
    ContentBlock,
]

_BLOCK_TYPE_CLASS_MAP = {
    "title": HeadingBlock,
    "heading": HeadingBlock,
    "paragraph": ParagraphBlock,
    "ordered_list": ListBlock,
    "unordered_list": ListBlock,
    "table": TableBlock,
    "warning": WarningBlock,
    "note": WarningBlock,
    "reference": ReferenceBlock,
    "footnote": ReferenceBlock,
}


def _coerce_content_blocks(value: object) -> tuple[StructuredContentBlock, ...]:
    raw_items = _to_tuple(value)
    result: list[StructuredContentBlock] = []
    for item in raw_items:
        if isinstance(item, ContentBlock):
            result.append(item)
        elif isinstance(item, dict):
            btype = item.get("block_type")
            target_cls = _BLOCK_TYPE_CLASS_MAP.get(btype, ContentBlock)
            result.append(target_cls.model_validate(item))
        else:
            raise ValueError("Content block must be ContentBlock or dict.")
    return tuple(result)


# ==========================================================
# STATISTICS, DOCUMENT OUTPUT, QUALITY & MANIFEST SCHEMAS
# ==========================================================

class ExtractionStatistics(RegistryBaseSchema):
    """Quantitative technical extraction indicators (not clinical accuracy)."""

    raw_file_size_bytes: int = Field(ge=0)
    extracted_char_count: int = Field(ge=0)
    extracted_word_count: int = Field(ge=0)
    heading_count: int = Field(ge=0)
    paragraph_count: int = Field(ge=0)
    list_count: int = Field(ge=0)
    table_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    reference_count: int = Field(ge=0)
    footnote_count: int = Field(ge=0)
    content_block_count: int = Field(ge=0)
    page_count: int | None = Field(default=None, ge=0)
    extraction_duration_seconds: float = Field(ge=0.0)
    extraction_warning_count: int = Field(ge=0)


class ExtractedDocument(RegistryBaseSchema):
    """Immutable candidate-review extracted document artifact."""

    schema_version: str = EXTRACTION_SCHEMA_VERSION
    source_id: str
    organization_id: str
    document_title: str
    source_url: str
    official_document_url: str
    publication_date: date | None = None
    last_updated_date: date | None = None
    document_version: str | None = None
    language: SupportedLanguage
    medical_domains: tuple[MedicalDomain, ...]
    target_audience: str
    geographic_scope: str
    license_status: LicenseStatus
    license_reference: str | None = None
    attribution_requirements: str | None = None
    usage_restrictions: tuple[str, ...] = ()
    refresh_requirements: str | None = None
    raw_file_path: str
    raw_file_sha256: str
    extraction_timestamp: str
    extraction_method: ExtractionMethod
    parser_version: str
    document_format: CollectionDocumentFormat
    content_blocks: tuple[StructuredContentBlock, ...]
    statistics: ExtractionStatistics
    extraction_quality_status: ExtractionQualityStatus
    extraction_warnings: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    clinical_review_status: Literal["PENDING", "IN_REVIEW", "REJECTED"] = "PENDING"
    ingestion_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False
    clinical_use_allowed: Literal[False] = False

    @field_validator("schema_version")
    @classmethod
    def validate_schema_ver(cls, value: str) -> str:
        if value not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"Unsupported schema_version: {value!r}")
        return value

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

    @field_validator(
        "document_title",
        "target_audience",
        "geographic_scope",
        "raw_file_path",
        "extraction_timestamp",
        "parser_version",
    )
    @classmethod
    def validate_req_strings(cls, value: str, info) -> str:
        return _validate_non_empty_text(value, info.field_name)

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

    @field_validator(
        "document_version",
        "license_reference",
        "attribution_requirements",
        "refresh_requirements",
    )
    @classmethod
    def validate_opt_strings(cls, value: str | None, info) -> str | None:
        return _validate_optional_text(value, info.field_name)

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

    @field_validator("usage_restrictions", "extraction_warnings", "limitations", mode="before")
    @classmethod
    def validate_str_tuples(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @field_validator("raw_file_sha256")
    @classmethod
    def validate_sha(cls, value: str) -> str:
        return _validate_sha256(value)

    @field_validator("content_blocks", mode="before")
    @classmethod
    def validate_blocks(cls, value: object) -> tuple[StructuredContentBlock, ...]:
        return _coerce_content_blocks(value)

    @field_validator("ingestion_allowed", mode="before")
    @classmethod
    def reject_ingestion(cls, value: object) -> bool:
        if value is not False:
            raise ValueError("Extracted candidate document cannot set ingestion_allowed=True.")
        return False

    @field_validator("patient_facing_allowed", mode="before")
    @classmethod
    def reject_patient_facing(cls, value: object) -> bool:
        if value is not False:
            raise ValueError("Extracted document cannot set patient_facing_allowed=True.")
        return False

    @field_validator("clinical_use_allowed", mode="before")
    @classmethod
    def reject_clinical_use(cls, value: object) -> bool:
        if value is not False:
            raise ValueError("Extracted document cannot set clinical_use_allowed=True.")
        return False

    @model_validator(mode="after")
    def validate_block_sequence_and_safety(self) -> ExtractedDocument:
        seen_ids: set[str] = set()
        for expected_idx, block in enumerate(self.content_blocks):
            if block.block_order != expected_idx:
                raise ValueError(
                    f"Content block order gap or mismatch: expected {expected_idx}, got {block.block_order}."
                )
            if block.block_id in seen_ids:
                raise ValueError(f"Duplicate block_id detected: {block.block_id}")
            seen_ids.add(block.block_id)
        return self


class ExtractionQualityResult(RegistryBaseSchema):
    """Structured outcome from technical extraction quality validation."""

    source_id: str
    quality_status: ExtractionQualityStatus
    checks: tuple[tuple[str, bool], ...] = ()
    warnings: tuple[str, ...] = ()
    failure_reasons: tuple[str, ...] = ()
    statistics: ExtractionStatistics
    is_technically_valid: bool
    requires_technical_review: bool
    clinical_approval_granted: Literal[False] = False
    ingestion_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False

    @field_validator("warnings", "failure_reasons", mode="before")
    @classmethod
    def validate_str_lists(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @model_validator(mode="after")
    def validate_status_consistency(self) -> ExtractionQualityResult:
        if self.quality_status == "PASS" and self.failure_reasons:
            raise ValueError("PASS quality status cannot carry failure_reasons.")
        if self.quality_status in ("FAILED", "BLOCKED") and self.is_technically_valid:
            raise ValueError("FAILED/BLOCKED document cannot claim is_technically_valid=True.")
        return self


class ExtractionFailureResult(RegistryBaseSchema):
    """Structured error record for blocked or failed extraction attempts."""

    source_id: str
    organization_id: str
    document_title: str
    document_format: CollectionDocumentFormat
    quality_status: Literal["FAILED", "BLOCKED"]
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


class ExtractionInventoryEntry(RegistryBaseSchema):
    """Per-document extraction summary row saved in extraction_manifest.json."""

    source_id: str
    organization_id: str
    document_title: str
    document_format: CollectionDocumentFormat
    raw_file_path: str
    raw_file_size_bytes: int = Field(ge=0)
    extraction_permission_status: str
    extraction_quality_status: ExtractionQualityStatus
    extracted_char_count: int = Field(ge=0)
    extracted_word_count: int = Field(ge=0)
    content_block_count: int = Field(ge=0)
    heading_count: int = Field(ge=0)
    paragraph_count: int = Field(ge=0)
    list_count: int = Field(ge=0)
    table_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    reference_count: int = Field(ge=0)
    clinical_review_status: Literal["PENDING", "IN_REVIEW", "REJECTED"] = "PENDING"
    ingestion_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False
    output_filename: str | None = None
    warnings: tuple[str, ...] = ()
    failure_reasons: tuple[str, ...] = ()

    @field_validator("warnings", "failure_reasons", mode="before")
    @classmethod
    def validate_tuples(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)


class ExtractionSummary(RegistryBaseSchema):
    """Quantitative and governance summary across the Step 12.6 extraction run."""

    total_collected_documents: int = Field(ge=0)
    documents_permitted_for_extraction: int = Field(ge=0)
    successfully_extracted_pass: int = Field(ge=0)
    documents_requiring_technical_review: int = Field(ge=0)
    blocked_documents: int = Field(ge=0)
    failed_extractions: int = Field(ge=0)
    html_documents_extracted: int = Field(ge=0)
    pdf_documents_extracted: int = Field(ge=0)
    text_documents_extracted: int = Field(ge=0)
    total_extracted_characters: int = Field(ge=0)
    total_extracted_words: int = Field(ge=0)
    total_content_blocks: int = Field(ge=0)
    total_headings: int = Field(ge=0)
    total_paragraphs: int = Field(ge=0)
    total_lists: int = Field(ge=0)
    total_tables: int = Field(ge=0)
    total_warning_blocks: int = Field(ge=0)
    total_reference_blocks: int = Field(ge=0)
    pending_clinical_reviews: int = Field(ge=0)
    approved_clinical_reviews: int = Field(ge=0)
    eligible_for_production_ingestion: int = Field(ge=0)
    clinical_use_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False


class ExtractionManifest(RegistryBaseSchema):
    """Top-level manifest persisted to knowledge_base/medical/sources/extraction_manifest.json."""

    schema_version: str = EXTRACTION_SCHEMA_VERSION
    generated_at_utc: str
    parser_version: str
    candidate_review_dir: str
    extraction_metadata_dir: str
    quality_status_definitions: dict[str, str]
    summary: ExtractionSummary
    inventory: tuple[ExtractionInventoryEntry, ...] = ()
    failures: tuple[ExtractionFailureResult, ...] = ()

    @field_validator("schema_version")
    @classmethod
    def validate_ver(cls, value: str) -> str:
        if value not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"Unsupported schema_version: {value!r}")
        return value

    @field_validator("inventory", "failures", mode="before")
    @classmethod
    def validate_lists(cls, value: object) -> tuple:
        return _to_tuple(value)
