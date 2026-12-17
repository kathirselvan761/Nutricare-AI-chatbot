"""
NutriCare AI - Medical Document Collection Schemas.

Strict, frozen Pydantic v2 schemas for organization verification evidence,
document discovery, license/usage permission assessments, download eligibility,
secure download results, integrity verification, clinical review queues,
and collection manifests.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Literal

from pydantic import (
    Field,
    field_validator,
    model_validator,
)

from chatbot.rag.source_config import (
    SUPPORTED_DOCUMENT_FORMATS,
    SUPPORTED_LANGUAGES,
    SUPPORTED_MEDICAL_DOMAINS,
    SUPPORTED_SCHEMA_VERSIONS,
    SourceConfigError,
    validate_https_url,
)
from chatbot.rag.source_schemas import (
    LicenseStatus,
    MedicalDomain,
    OrganizationType,
    PERMITTED_LICENSE_STATUSES,
    RegistryBaseSchema,
    SupportedLanguage,
    UsagePermissionState,
    _parse_str_tuple,
    _parse_strict_date,
    _validate_non_empty_text,
    _validate_optional_text,
)


_ORG_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_SOURCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_DOMAIN_RE = re.compile(
    r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$"
)

OrgVerificationResultStatus = Literal["PENDING", "VERIFIED", "REJECTED"]
DownloadStatus = Literal["DOWNLOADED", "SKIPPED_EXISTS", "BLOCKED", "FAILED"]
BlockedCategory = Literal[
    "UNVERIFIED_ORG",
    "UNRESOLVED_LICENSE",
    "RESTRICTED_LICENSE",
    "UNSAFE_URL",
    "DOWNLOAD_FAILED",
    "INTEGRITY_FAILED",
    "LIMIT_REACHED",
    "MISSING_METADATA",
]
CollectionDocumentFormat = Literal["pdf", "html", "txt", "md"]


def _validate_url_list(value: object, field_name: str) -> tuple[str, ...]:
    urls = _parse_str_tuple(value, min_items=0, unique=True)
    for item in urls:
        try:
            validate_https_url(item, field_name=field_name)
        except SourceConfigError as error:
            raise ValueError(str(error)) from None
    return urls


# ==========================================================
# 1. ORGANIZATION VERIFICATION EVIDENCE
# ==========================================================

class OrganizationVerificationEvidence(RegistryBaseSchema):
    """Evidence record establishing (or leaving pending) official publisher identity."""

    organization_id: str
    organization_name: str
    official_website: str
    official_hostname: str
    verified_subdomains: tuple[str, ...] = ()
    organization_type: OrganizationType
    geographic_scope: str
    medical_knowledge_relevance: str
    publisher_identity_verified: bool = False
    evidence_urls: tuple[str, ...] = ()
    verification_status: OrgVerificationResultStatus = "PENDING"
    verification_date: date | None = None
    verification_limitations: tuple[str, ...] = ()
    notes: str = ""

    @field_validator("organization_id")
    @classmethod
    def validate_org_id(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "organization_id")
        if not _ORG_ID_RE.fullmatch(trimmed):
            raise ValueError("Invalid organization_id format.")
        return trimmed

    @field_validator(
        "organization_name",
        "geographic_scope",
        "medical_knowledge_relevance",
    )
    @classmethod
    def validate_non_empty(cls, value: str, info) -> str:
        return _validate_non_empty_text(value, info.field_name)

    @field_validator("official_website")
    @classmethod
    def validate_website(cls, value: str) -> str:
        try:
            return validate_https_url(value, field_name="official_website")
        except SourceConfigError as error:
            raise ValueError(str(error)) from None

    @field_validator("official_hostname")
    @classmethod
    def validate_hostname(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "official_hostname").lower()
        if not _DOMAIN_RE.fullmatch(trimmed):
            raise ValueError(f"Invalid official_hostname: {value}")
        return trimmed

    @field_validator("verified_subdomains", mode="before")
    @classmethod
    def validate_subdomains(cls, value: object) -> tuple[str, ...]:
        domains = _parse_str_tuple(value, min_items=0, unique=True)
        normalized: list[str] = []
        for domain in domains:
            lowered = domain.lower()
            if not _DOMAIN_RE.fullmatch(lowered):
                raise ValueError(f"Invalid subdomain: {domain}")
            normalized.append(lowered)
        if len(set(normalized)) != len(normalized):
            raise ValueError("Duplicate verified_subdomains are not permitted.")
        return tuple(normalized)

    @field_validator("evidence_urls", mode="before")
    @classmethod
    def validate_evidence_urls(cls, value: object) -> tuple[str, ...]:
        return _validate_url_list(value, "evidence_urls")

    @field_validator("verification_date", mode="before")
    @classmethod
    def validate_date(cls, value: object) -> date | None:
        return _parse_strict_date(value)

    @field_validator("verification_limitations", mode="before")
    @classmethod
    def validate_limitations(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @field_validator("notes")
    @classmethod
    def validate_notes(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def validate_consistency(self) -> OrganizationVerificationEvidence:
        from urllib.parse import urlsplit

        site_host = (urlsplit(self.official_website).hostname or "").lower()
        if site_host != self.official_hostname and site_host not in self.verified_subdomains:
            raise ValueError(
                "official_website hostname must match official_hostname or verified_subdomains."
            )

        for sub in self.verified_subdomains:
            if sub != self.official_hostname and not sub.endswith(
                f".{self.official_hostname}"
            ):
                raise ValueError(
                    f"Subdomain '{sub}' does not belong to official_hostname '{self.official_hostname}'."
                )

        if self.verification_status == "PENDING" and self.verification_date is not None:
            raise ValueError("Pending evidence cannot carry verification_date.")

        if self.verification_status == "VERIFIED":
            if (
                not self.publisher_identity_verified
                or not self.evidence_urls
                or self.verification_date is None
            ):
                raise ValueError(
                    "VERIFIED evidence requires publisher_identity_verified, evidence_urls, and verification_date."
                )

        return self


# ==========================================================
# 2. DOCUMENT DISCOVERY AND CANDIDATE SCHEMAS
# ==========================================================

class MedicalDocumentDiscoveryResult(RegistryBaseSchema):
    """Metadata recorded during official medical document discovery."""

    source_id: str
    organization_id: str
    document_title: str
    document_type: CollectionDocumentFormat
    source_url: str
    official_document_url: str
    publication_date: date | None = None
    last_updated_date: date | None = None
    document_version: str | None = None
    language: SupportedLanguage
    medical_domains: tuple[MedicalDomain, ...]
    target_audience: str
    geographic_scope: str
    license_reference: str | None = None
    license_status: LicenseStatus = "UNKNOWN"
    usage_permission_status: UsagePermissionState = "PENDING"
    discovery_date: date
    relevance_notes: str
    known_limitations: tuple[str, ...] = ()

    @field_validator("source_id")
    @classmethod
    def validate_source_id(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "source_id")
        if not _SOURCE_ID_RE.fullmatch(trimmed):
            raise ValueError("Invalid source_id format.")
        return trimmed

    @field_validator("organization_id")
    @classmethod
    def validate_org_id(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "organization_id")
        if not _ORG_ID_RE.fullmatch(trimmed):
            raise ValueError("Invalid organization_id format.")
        return trimmed

    @field_validator(
        "document_title",
        "target_audience",
        "geographic_scope",
        "relevance_notes",
    )
    @classmethod
    def validate_texts(cls, value: str, info) -> str:
        return _validate_non_empty_text(value, info.field_name)

    @field_validator("document_type")
    @classmethod
    def validate_format(cls, value: str) -> str:
        if value not in SUPPORTED_DOCUMENT_FORMATS:
            raise ValueError(f"Unsupported document format: {value}")
        return value

    @field_validator("language")
    @classmethod
    def validate_lang(cls, value: str) -> str:
        if value not in SUPPORTED_LANGUAGES:
            raise ValueError(f"Unsupported language: {value}")
        return value

    @field_validator("source_url", "official_document_url")
    @classmethod
    def validate_urls(cls, value: str, info) -> str:
        try:
            return validate_https_url(value, field_name=info.field_name)
        except SourceConfigError as error:
            raise ValueError(str(error)) from None

    @field_validator(
        "publication_date",
        "last_updated_date",
        "discovery_date",
        mode="before",
    )
    @classmethod
    def validate_dates(cls, value: object) -> date | None:
        return _parse_strict_date(value)

    @field_validator("document_version", "license_reference")
    @classmethod
    def validate_opt(cls, value: str | None, info) -> str | None:
        return _validate_optional_text(value, info.field_name)

    @field_validator("medical_domains", mode="before")
    @classmethod
    def validate_domains(cls, value: object) -> tuple[str, ...]:
        domains = _parse_str_tuple(value, min_items=1, unique=True)
        for domain in domains:
            if domain not in SUPPORTED_MEDICAL_DOMAINS:
                raise ValueError(f"Unsupported medical domain: {domain}")
        return domains

    @field_validator("known_limitations", mode="before")
    @classmethod
    def validate_limits(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @model_validator(mode="after")
    def validate_chronology(self) -> MedicalDocumentDiscoveryResult:
        if self.publication_date and self.last_updated_date:
            if self.last_updated_date < self.publication_date:
                raise ValueError("last_updated_date cannot precede publication_date.")
        return self


# ==========================================================
# 3. COPYRIGHT, LICENSE AND USAGE PERMISSION SCHEMAS
# ==========================================================

class LicenseVerificationEvidence(RegistryBaseSchema):
    """Document-level copyright and license evidence."""

    source_id: str
    license_status: LicenseStatus = "UNKNOWN"
    license_reference: str | None = None
    license_evidence_url: str | None = None
    verified_date: date | None = None
    attribution_text: str | None = None
    commercial_use_allowed: bool | None = None
    redistribution_allowed: bool | None = None
    restrictions: tuple[str, ...] = ()
    notes: str = ""

    @field_validator("source_id")
    @classmethod
    def validate_sid(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "source_id")
        if not _SOURCE_ID_RE.fullmatch(trimmed):
            raise ValueError("Invalid source_id format.")
        return trimmed

    @field_validator("license_reference", "attribution_text")
    @classmethod
    def validate_opt_text(cls, value: str | None, info) -> str | None:
        return _validate_optional_text(value, info.field_name)

    @field_validator("license_evidence_url")
    @classmethod
    def validate_ev_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        try:
            return validate_https_url(value, field_name="license_evidence_url")
        except SourceConfigError as error:
            raise ValueError(str(error)) from None

    @field_validator("verified_date", mode="before")
    @classmethod
    def validate_date(cls, value: object) -> date | None:
        return _parse_strict_date(value)

    @field_validator("restrictions", mode="before")
    @classmethod
    def validate_restrictions(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @field_validator("notes")
    @classmethod
    def validate_notes(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def validate_license_evidence(self) -> LicenseVerificationEvidence:
        if self.license_status in PERMITTED_LICENSE_STATUSES:
            if not self.license_reference or not self.license_evidence_url or self.verified_date is None:
                raise ValueError(
                    "Permitted license status requires license_reference, license_evidence_url, and verified_date."
                )
        if self.license_status == "CREATIVE_COMMONS_VERIFIED" and not self.attribution_text:
            raise ValueError(
                "Creative Commons license requires explicit attribution_text."
            )
        return self


class UsagePermissionAssessment(RegistryBaseSchema):
    """Granular permission matrix separating reading, download, storage, and RAG."""

    source_id: str
    public_reading_permitted: bool | None = None
    local_download_permitted: bool | None = None
    local_storage_permitted: bool | None = None
    text_extraction_permitted: bool | None = None
    indexing_embedding_permitted: bool | None = None
    rag_processing_permitted: bool | None = None
    quotation_permitted: bool | None = None
    redistribution_permitted: bool | None = None
    commercial_use_permitted: bool | None = None
    download_permission_status: UsagePermissionState = "PENDING"
    rag_permission_status: UsagePermissionState = "PENDING"
    attribution_required: bool = True
    attribution_text: str | None = None
    missing_permissions: tuple[str, ...] = ()
    restrictions: tuple[str, ...] = ()

    @field_validator("source_id")
    @classmethod
    def validate_sid(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "source_id")
        if not _SOURCE_ID_RE.fullmatch(trimmed):
            raise ValueError("Invalid source_id format.")
        return trimmed

    @field_validator("attribution_text")
    @classmethod
    def validate_attr(cls, value: str | None) -> str | None:
        return _validate_optional_text(value, "attribution_text")

    @field_validator("missing_permissions", "restrictions", mode="before")
    @classmethod
    def validate_lists(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @model_validator(mode="after")
    def validate_permission_gates(self) -> UsagePermissionAssessment:
        if self.download_permission_status == "VERIFIED_ALLOWED":
            if self.local_download_permitted is not True or self.local_storage_permitted is not True:
                raise ValueError(
                    "VERIFIED_ALLOWED download permission requires local_download_permitted and local_storage_permitted."
                )
            if self.attribution_required and not self.attribution_text:
                raise ValueError(
                    "attribution_text is required when attribution_required is True."
                )
        if self.rag_permission_status == "VERIFIED_ALLOWED":
            if (
                self.text_extraction_permitted is not True
                or self.indexing_embedding_permitted is not True
                or self.rag_processing_permitted is not True
            ):
                raise ValueError(
                    "VERIFIED_ALLOWED RAG permission requires extraction, indexing, and RAG processing permissions."
                )
        return self


class CandidateMedicalDocument(RegistryBaseSchema):
    """Full candidate document package before clinical review."""

    discovery: MedicalDocumentDiscoveryResult
    license_evidence: LicenseVerificationEvidence
    usage_permission: UsagePermissionAssessment
    source_authenticity_verified: bool = False
    clinical_review_status: Literal["PENDING", "IN_REVIEW", "REJECTED"] = "PENDING"
    ingestion_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False

    @model_validator(mode="after")
    def validate_matching_ids(self) -> CandidateMedicalDocument:
        sid = self.discovery.source_id
        if self.license_evidence.source_id != sid:
            raise ValueError("license_evidence.source_id mismatch.")
        if self.usage_permission.source_id != sid:
            raise ValueError("usage_permission.source_id mismatch.")
        return self


# ==========================================================
# 4. ELIGIBILITY, DOWNLOAD, INTEGRITY, QUEUE AND MANIFESTS
# ==========================================================

class DownloadEligibility(RegistryBaseSchema):
    """Fail-closed download authorization result."""

    source_id: str
    eligible: bool
    download_allowed: bool
    checks: tuple[tuple[str, bool], ...] = ()
    reasons: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_consistency(self) -> DownloadEligibility:
        if self.eligible != self.download_allowed:
            raise ValueError("eligible and download_allowed must match.")
        if self.eligible and self.reasons:
            raise ValueError("Eligible download cannot have blocking reasons.")
        if not self.eligible and not self.reasons:
            raise ValueError("Blocked download must specify reasons.")
        return self


class SecureDownloadResult(RegistryBaseSchema):
    """Outcome of one secure HTTPS download attempt."""

    source_id: str
    source_url: str
    final_url: str
    status: DownloadStatus
    http_status: int | None = None
    content_type: str | None = None
    resolved_ip: str | None = None
    local_file_path: str | None = None
    file_size_bytes: int = Field(ge=0)
    decompressed_size_bytes: int = Field(ge=0)
    file_sha256: str | None = None
    redirect_count: int = Field(ge=0)
    downloaded_at_utc: str
    error_reason: str | None = None

    @field_validator("file_sha256")
    @classmethod
    def validate_sha(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = value.strip().lower()
        if not _SHA256_RE.fullmatch(trimmed):
            raise ValueError("Invalid SHA256 digest.")
        return trimmed


class DocumentIntegrityResult(RegistryBaseSchema):
    """Result of offline file format, signature, containment, and SHA256 checks."""

    source_id: str
    passed: bool
    file_exists: bool
    safe_path_ok: bool
    safe_filename_ok: bool
    extension_ok: bool
    non_empty_ok: bool
    size_within_limit_ok: bool
    mime_consistent_ok: bool
    signature_ok: bool
    sha256_ok: bool
    no_executable_or_archive_ok: bool
    no_html_masquerade_ok: bool
    file_size_bytes: int = Field(ge=0)
    computed_sha256: str | None = None
    reasons: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()

    @field_validator("reasons", "limitations", mode="before")
    @classmethod
    def validate_integrity_tuples(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)


class ClinicalReviewQueueEntry(RegistryBaseSchema):
    """Pending human clinical review entry created for a collected candidate."""

    source_id: str
    organization_id: str
    document_title: str
    local_file_path: str
    file_sha256: str
    language: SupportedLanguage
    medical_domains: tuple[MedicalDomain, ...]
    license_status: LicenseStatus
    license_reference: str
    download_permission_status: UsagePermissionState
    rag_permission_status: UsagePermissionState
    clinical_review_status: Literal["PENDING"] = "PENDING"
    ingestion_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False
    queued_at_utc: str
    review_checklist: tuple[str, ...]
    limitations: tuple[str, ...] = ()

    @field_validator("medical_domains", mode="before")
    @classmethod
    def validate_queue_domains(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=1, unique=True)

    @field_validator("review_checklist", "limitations", mode="before")
    @classmethod
    def validate_queue_lists(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)


class BlockedSourceEntry(RegistryBaseSchema):
    """Record documenting why a candidate was blocked from download or registration."""

    source_id: str
    organization_id: str
    document_title: str
    source_url: str
    reason_category: BlockedCategory
    reasons: tuple[str, ...]
    blocked_at_utc: str

    @field_validator("reasons", mode="before")
    @classmethod
    def validate_blocked_reasons(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=1, unique=False)


class CollectionSummary(RegistryBaseSchema):
    """Immutable quantitative and safety summary of Step 12.5 collection."""

    total_organizations: int = Field(ge=0)
    verified_organizations: int = Field(ge=0)
    pending_organizations: int = Field(ge=0)
    discovered_documents: int = Field(ge=0)
    downloaded_documents: int = Field(ge=0)
    blocked_documents: int = Field(ge=0)
    registered_documents: int = Field(ge=0)
    eligible_documents: int = Field(ge=0)
    english_documents: int = Field(ge=0)
    tamil_documents: int = Field(ge=0)
    represented_domains: tuple[str, ...]
    domains_with_eligible_docs: tuple[str, ...]
    missing_domains: tuple[str, ...]
    download_permissions_verified: int = Field(ge=0)
    rag_permissions_verified: int = Field(ge=0)
    unknown_licenses: int = Field(ge=0)
    pending_clinical_reviews: int = Field(ge=0)
    approved_clinical_reviews: int = Field(ge=0)
    total_downloaded_bytes: int = Field(ge=0)
    clinical_use_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False


    @field_validator(
        "represented_domains",
        "domains_with_eligible_docs",
        "missing_domains",
        mode="before",
    )
    @classmethod
    def validate_domain_tuples(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)


class CollectionManifest(RegistryBaseSchema):
    """Top-level manifest persisted to collection_manifest.json."""

    schema_version: str
    generated_at_utc: str
    collection_mode: Literal["OFFLINE_GOVERNED_COLLECTION", "LIVE_OFFICIAL_COLLECTION"]
    live_network_downloads_enabled: bool
    summary: CollectionSummary
    downloaded_documents: tuple[SecureDownloadResult, ...] = ()
    blocked_documents: tuple[BlockedSourceEntry, ...] = ()
    clinical_review_queue: tuple[ClinicalReviewQueueEntry, ...] = ()

    @field_validator("schema_version")
    @classmethod
    def validate_ver(cls, value: str) -> str:
        if value not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"Unsupported schema_version: {value}")
        return value

    @field_validator(
        "downloaded_documents",
        "blocked_documents",
        "clinical_review_queue",
        mode="before",
    )
    @classmethod
    def validate_collection_tuples(cls, value: object) -> tuple:
        if isinstance(value, tuple):
            return value
        if isinstance(value, list):
            return tuple(value)
        raise ValueError("Expected a list or tuple.")
