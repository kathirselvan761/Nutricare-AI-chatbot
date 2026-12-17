"""
NutriCare AI - Medical Source Registry Schemas.

Strict, immutable Pydantic v2 schemas for medical source organizations,
medical document metadata, verification statuses, source policies,
ingestion eligibility assessments, and registry validation summaries.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from chatbot.rag.source_config import (
    SUPPORTED_DOCUMENT_TYPES,
    SUPPORTED_LANGUAGES,
    SUPPORTED_MEDICAL_DOMAINS,
    SUPPORTED_SCHEMA_VERSIONS,
    SourceConfigError,
    validate_https_url,
)


# ==========================================================
# PATTERNS AND LITERAL STATUS TYPES
# ==========================================================

_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_DOC_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")
_SHA256_PATTERN = re.compile(r"^[0-9a-fA-F]{64}$")
_ISO_DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DOMAIN_PATTERN = re.compile(
    r"^(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$"
)

OrganizationStatus = Literal[
    "CANDIDATE",
    "ACTIVE",
    "SUSPENDED",
    "REJECTED",
    "RETIRED",
]

OrganizationType = Literal[
    "international_health_agency",
    "national_research_council",
    "government_ministry",
    "medical_association",
    "public_health_portal",
    "food_safety_authority",
    "academic_medical_center",
]

SourceVerificationStatus = Literal[
    "PENDING",
    "VERIFIED",
    "REJECTED",
    "SUSPENDED",
    "EXPIRED",
]

DocumentReviewStatus = Literal[
    "PENDING",
    "IN_REVIEW",
    "APPROVED",
    "REJECTED",
    "EXPIRED",
    "REQUIRES_UPDATE",
]

LicenseStatus = Literal[
    "UNKNOWN",
    "PROPRIETARY_RESTRICTED",
    "ALL_RIGHTS_RESERVED",
    "PERMISSION_REQUIRED",
    "OPEN_ACCESS_VERIFIED",
    "CREATIVE_COMMONS_VERIFIED",
    "PUBLIC_DOMAIN_VERIFIED",
    "EXPLICIT_WRITTEN_PERMISSION",
    "DENIED",
]

UsagePermissionState = Literal[
    "PENDING",
    "VERIFIED_ALLOWED",
    "DENIED",
    "UNKNOWN",
]

DocumentStatus = Literal[
    "CANDIDATE",
    "PENDING",
    "VERIFIED",
    "APPROVED",
    "REJECTED",
    "WITHDRAWN",
    "SUPERSEDED",
    "EXPIRED",
]

SupportedLanguage = Literal["en", "ta"]

DocumentType = Literal[
    "pdf",
    "html",
    "txt",
    "md",
    "guideline",
    "fact_sheet",
    "manual",
    "reference",
]

MedicalDomain = Literal[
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
]

PERMITTED_LICENSE_STATUSES = frozenset({
    "OPEN_ACCESS_VERIFIED",
    "CREATIVE_COMMONS_VERIFIED",
    "PUBLIC_DOMAIN_VERIFIED",
    "EXPLICIT_WRITTEN_PERMISSION",
})

NON_HUMAN_REVIEWER_TOKENS = frozenset({
    "ai",
    "llm",
    "gemini",
    "chatgpt",
    "gpt",
    "bot",
    "automated",
    "system",
    "agent",
    "antigravity",
})


# ==========================================================
# SHARED STRICT PARSING HELPERS
# ==========================================================

def _parse_strict_date(value: object) -> date | None:
    """Accept only None, datetime.date (not datetime), or strict YYYY-MM-DD."""
    if value is None:
        return None
    if type(value) is date:
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not _ISO_DATE_PATTERN.fullmatch(stripped):
            raise ValueError("Date must use strict YYYY-MM-DD format.")
        return date.fromisoformat(stripped)
    raise ValueError("Invalid date value.")


def _parse_str_tuple(
    value: object,
    *,
    min_items: int = 0,
    unique: bool = False,
) -> tuple[str, ...]:
    """Convert a JSON list or tuple of non-empty strings into an immutable tuple."""
    if not isinstance(value, (list, tuple)):
        raise ValueError("Expected a list or tuple of strings.")
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError("All elements must be strings.")
        text = item.strip()
        if not text:
            raise ValueError("String elements cannot be empty or whitespace.")
        cleaned.append(text)
    if len(cleaned) < min_items:
        raise ValueError(f"Expected at least {min_items} item(s).")
    if unique and len(set(cleaned)) != len(cleaned):
        raise ValueError("Duplicate entries are not permitted.")
    return tuple(cleaned)


def _validate_non_empty_text(value: object, field_name: str) -> str:
    """Validate and trim a required non-empty string without type coercion."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    trimmed = value.strip()
    if not trimmed:
        raise ValueError(f"{field_name} cannot be empty.")
    return trimmed


def _validate_optional_text(value: object, field_name: str) -> str | None:
    """Validate optional stripped string; empty strings are rejected."""
    if value is None:
        return None
    return _validate_non_empty_text(value, field_name)


def _validate_https_url_syntax(value: object, field_name: str) -> str:
    """Perform strict offline HTTPS URL check via shared configuration validator."""
    try:
        return validate_https_url(value, field_name=field_name)
    except SourceConfigError as error:
        raise ValueError(str(error)) from None


# ==========================================================
# BASE STRICT SCHEMA
# ==========================================================

class RegistryBaseSchema(BaseModel):
    """Strict, frozen, extra-forbid base schema for registry objects."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        validate_default=True,
        allow_inf_nan=False,
    )


# ==========================================================
# STATUS SUB-SCHEMAS
# ==========================================================

class SourceVerificationRecord(RegistryBaseSchema):
    """Explicit verification status record for an organization or source."""

    status: SourceVerificationStatus = "PENDING"
    verified_at: date | None = None
    notes: str = ""

    @field_validator("verified_at", mode="before")
    @classmethod
    def validate_verified_at(cls, value: object) -> date | None:
        return _parse_strict_date(value)

    @model_validator(mode="after")
    def validate_consistency(self) -> SourceVerificationRecord:
        if self.status == "PENDING" and self.verified_at is not None:
            raise ValueError("Pending verification cannot specify verified_at.")
        if self.status == "VERIFIED" and self.verified_at is None:
            raise ValueError("Verified status requires verified_at date.")
        return self


class DocumentReviewStatusInfo(RegistryBaseSchema):
    """Structured clinical review status representation."""

    clinical_review_status: DocumentReviewStatus = "PENDING"
    reviewed_by: str | None = None
    review_date: date | None = None
    next_review_date: date | None = None

    @field_validator("review_date", "next_review_date", mode="before")
    @classmethod
    def validate_dates(cls, value: object) -> date | None:
        return _parse_strict_date(value)

    @field_validator("reviewed_by")
    @classmethod
    def validate_reviewer(cls, value: str | None) -> str | None:
        return _validate_optional_text(value, "reviewed_by")

    @model_validator(mode="after")
    def validate_review_state(self) -> DocumentReviewStatusInfo:
        if self.review_date and self.next_review_date:
            if self.next_review_date <= self.review_date:
                raise ValueError(
                    "next_review_date must be later than review_date."
                )
        if self.clinical_review_status == "APPROVED":
            if (
                not self.reviewed_by
                or self.review_date is None
                or self.next_review_date is None
            ):
                raise ValueError(
                    "Approved clinical review requires reviewer and review dates."
                )
            if self.reviewed_by.lower() in NON_HUMAN_REVIEWER_TOKENS:
                raise ValueError("Clinical reviewer must be a qualified human.")
        return self


class UsagePermissionStatus(RegistryBaseSchema):
    """Structured copyright and usage permission assessment."""

    license_status: LicenseStatus = "UNKNOWN"
    license_reference: str | None = None
    usage_permission_verified: bool = False
    permission_state: UsagePermissionState = "PENDING"

    @field_validator("license_reference")
    @classmethod
    def validate_ref(cls, value: str | None) -> str | None:
        return _validate_optional_text(value, "license_reference")

    @model_validator(mode="after")
    def validate_permission_consistency(self) -> UsagePermissionStatus:
        if self.usage_permission_verified:
            if self.license_status not in PERMITTED_LICENSE_STATUSES:
                raise ValueError(
                    "usage_permission_verified requires an allowed verified license."
                )
            if not self.license_reference:
                raise ValueError(
                    "usage_permission_verified requires license_reference."
                )
            if self.permission_state != "VERIFIED_ALLOWED":
                raise ValueError(
                    "permission_state must be VERIFIED_ALLOWED when verified."
                )
        elif self.permission_state == "VERIFIED_ALLOWED":
            raise ValueError(
                "permission_state cannot be VERIFIED_ALLOWED without verification."
            )
        return self


# ==========================================================
# ORGANIZATION SCHEMA
# ==========================================================

class MedicalSourceOrganization(RegistryBaseSchema):
    """Schema representing a candidate or verified medical source organization."""

    organization_id: str
    organization_name: str
    official_website: str
    allowed_domains: tuple[str, ...]
    country_or_region: str
    organization_type: OrganizationType
    supported_medical_domains: tuple[MedicalDomain, ...]
    organization_status: OrganizationStatus = "CANDIDATE"
    verification_status: SourceVerificationStatus = "PENDING"
    verification_date: date | None = None
    verification_notes: str = ""

    @field_validator("organization_id")
    @classmethod
    def validate_org_id(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "organization_id")
        if not _ID_PATTERN.fullmatch(trimmed):
            raise ValueError(
                "organization_id must be 2-64 lowercase alphanumeric/_/- chars."
            )
        return trimmed

    @field_validator("organization_name", "country_or_region")
    @classmethod
    def validate_required_strings(cls, value: str, info) -> str:
        return _validate_non_empty_text(value, info.field_name)

    @field_validator("official_website")
    @classmethod
    def validate_website(cls, value: str) -> str:
        return _validate_https_url_syntax(value, "official_website")

    @field_validator("allowed_domains", mode="before")
    @classmethod
    def validate_domains(cls, value: object) -> tuple[str, ...]:
        domains = _parse_str_tuple(value, min_items=1, unique=True)
        normalized: list[str] = []
        for domain in domains:
            lowered = domain.lower()
            if not _DOMAIN_PATTERN.fullmatch(lowered):
                raise ValueError(f"Invalid official domain: {domain}")
            normalized.append(lowered)
        if len(set(normalized)) != len(normalized):
            raise ValueError("Duplicate normalized domains are not permitted.")
        return tuple(normalized)

    @field_validator("supported_medical_domains", mode="before")
    @classmethod
    def validate_medical_domains(cls, value: object) -> tuple[str, ...]:
        domains = _parse_str_tuple(value, min_items=1, unique=True)
        for domain in domains:
            if domain not in SUPPORTED_MEDICAL_DOMAINS:
                raise ValueError(f"Unsupported medical domain: {domain}")
        return domains

    @field_validator("verification_date", mode="before")
    @classmethod
    def validate_verif_date(cls, value: object) -> date | None:
        return _parse_strict_date(value)

    @field_validator("verification_notes")
    @classmethod
    def validate_notes(cls, value: str) -> str:
        return value.strip()

    @model_validator(mode="after")
    def validate_organization_consistency(self) -> MedicalSourceOrganization:
        from urllib.parse import urlsplit

        host = (urlsplit(self.official_website).hostname or "").lower()
        if host not in self.allowed_domains:
            raise ValueError(
                "official_website hostname must be explicitly listed in allowed_domains."
            )

        if self.verification_status == "PENDING" and self.verification_date is not None:
            raise ValueError(
                "Pending organization must not have a fabricated verification_date."
            )

        if self.verification_status == "VERIFIED" and self.verification_date is None:
            raise ValueError(
                "Verified organization requires verification_date."
            )

        if self.organization_status == "ACTIVE" and self.verification_status != "VERIFIED":
            raise ValueError(
                "ACTIVE organization requires VERIFIED verification_status."
            )

        if (
            self.organization_status == "REJECTED"
            and self.verification_status == "VERIFIED"
        ):
            raise ValueError(
                "REJECTED organization cannot carry VERIFIED status."
            )

        return self


# ==========================================================
# MEDICAL DOCUMENT METADATA SCHEMA
# ==========================================================

class MedicalDocumentMetadata(RegistryBaseSchema):
    """Schema for an individual medical document record in the RAG registry."""

    source_id: str
    organization_id: str
    document_title: str
    document_type: DocumentType
    source_url: str
    official_document_url: str
    publication_date: date | None = None
    last_updated_date: date | None = None
    document_version: str | None = None
    language: SupportedLanguage
    medical_domains: tuple[MedicalDomain, ...]
    target_audience: str
    geographic_scope: str
    local_file_path: str | None = None
    file_sha256: str | None = None
    license_status: LicenseStatus = "UNKNOWN"
    license_reference: str | None = None
    usage_permission_verified: bool = False
    source_authenticity_verified: bool = False
    clinical_review_status: DocumentReviewStatus = "PENDING"
    reviewed_by: str | None = None
    review_date: date | None = None
    next_review_date: date | None = None
    document_status: DocumentStatus = "CANDIDATE"
    ingestion_allowed: bool = False
    patient_facing_allowed: Literal[False] = False
    limitations: tuple[str, ...] = ()
    notes: str = ""

    @field_validator("source_id")
    @classmethod
    def validate_source_id(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "source_id")
        if not _DOC_ID_PATTERN.fullmatch(trimmed):
            raise ValueError(
                "source_id must be 3-64 lowercase alphanumeric/_/- chars."
            )
        return trimmed

    @field_validator("organization_id")
    @classmethod
    def validate_org_id(cls, value: str) -> str:
        trimmed = _validate_non_empty_text(value, "organization_id")
        if not _ID_PATTERN.fullmatch(trimmed):
            raise ValueError("Invalid organization_id format.")
        return trimmed

    @field_validator("document_title", "target_audience", "geographic_scope")
    @classmethod
    def validate_required_text(cls, value: str, info) -> str:
        return _validate_non_empty_text(value, info.field_name)

    @field_validator("document_type")
    @classmethod
    def validate_doc_type(cls, value: str) -> str:
        if value not in SUPPORTED_DOCUMENT_TYPES:
            raise ValueError(f"Unsupported document_type: {value}")
        return value

    @field_validator("language")
    @classmethod
    def validate_language(cls, value: str) -> str:
        if value not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported document language '{value}'. "
                "Only official document languages ('en', 'ta') are permitted."
            )
        return value

    @field_validator("source_url", "official_document_url")
    @classmethod
    def validate_urls(cls, value: str, info) -> str:
        return _validate_https_url_syntax(value, info.field_name)

    @field_validator(
        "publication_date",
        "last_updated_date",
        "review_date",
        "next_review_date",
        mode="before",
    )
    @classmethod
    def validate_dates(cls, value: object) -> date | None:
        return _parse_strict_date(value)

    @field_validator(
        "document_version",
        "local_file_path",
        "license_reference",
        "reviewed_by",
    )
    @classmethod
    def validate_optional_strings(cls, value: str | None, info) -> str | None:
        return _validate_optional_text(value, info.field_name)

    @field_validator("file_sha256")
    @classmethod
    def validate_sha256(cls, value: str | None) -> str | None:
        if value is None:
            return None
        trimmed = _validate_non_empty_text(value, "file_sha256")
        if not _SHA256_PATTERN.fullmatch(trimmed):
            raise ValueError("file_sha256 must be a 64-character hex digest.")
        return trimmed.lower()

    @field_validator("medical_domains", mode="before")
    @classmethod
    def validate_domains(cls, value: object) -> tuple[str, ...]:
        domains = _parse_str_tuple(value, min_items=1, unique=True)
        for domain in domains:
            if domain not in SUPPORTED_MEDICAL_DOMAINS:
                raise ValueError(f"Unsupported medical domain: {domain}")
        return domains

    @field_validator("limitations", mode="before")
    @classmethod
    def validate_limitations(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=0, unique=False)

    @field_validator("notes")
    @classmethod
    def validate_notes(cls, value: str) -> str:
        return value.strip()

    @field_validator("patient_facing_allowed", mode="before")
    @classmethod
    def validate_patient_facing(cls, value: object) -> bool:
        if value is not False:
            raise ValueError(
                "patient_facing_allowed must remain False."
            )
        return False

    @model_validator(mode="after")
    def validate_document_consistency(self) -> MedicalDocumentMetadata:
        if self.publication_date and self.last_updated_date:
            if self.last_updated_date < self.publication_date:
                raise ValueError(
                    "last_updated_date cannot precede publication_date."
                )

        if self.review_date and self.next_review_date:
            if self.next_review_date <= self.review_date:
                raise ValueError(
                    "next_review_date must be later than review_date."
                )

        if self.usage_permission_verified:
            if self.license_status not in PERMITTED_LICENSE_STATUSES:
                raise ValueError(
                    "usage_permission_verified requires a permitted verified license."
                )
            if not self.license_reference:
                raise ValueError(
                    "usage_permission_verified requires license_reference."
                )

        if self.clinical_review_status == "APPROVED":
            if (
                not self.reviewed_by
                or self.review_date is None
                or self.next_review_date is None
            ):
                raise ValueError(
                    "Approved clinical review requires reviewed_by and review dates."
                )
            if self.reviewed_by.lower() in NON_HUMAN_REVIEWER_TOKENS:
                raise ValueError("Clinical reviewer must be a human expert.")

        if self.document_status == "APPROVED" or self.ingestion_allowed:
            missing: list[str] = []
            if self.document_status != "APPROVED":
                missing.append("document_status must be APPROVED")
            if not self.source_authenticity_verified:
                missing.append("source_authenticity_verified")
            if not self.usage_permission_verified:
                missing.append("usage_permission_verified")
            if self.license_status not in PERMITTED_LICENSE_STATUSES:
                missing.append("permitted license_status")
            if not self.license_reference:
                missing.append("license_reference")
            if self.clinical_review_status != "APPROVED":
                missing.append("clinical_review_status==APPROVED")
            if self.publication_date is None or not self.document_version:
                missing.append("publication_date and document_version")
            if not self.local_file_path or not self.file_sha256:
                missing.append("local_file_path and file_sha256")
            if missing:
                raise ValueError(
                    "Unverified document cannot claim approved/ingestion_allowed: "
                    + ", ".join(missing)
                )

        return self


# ==========================================================
# POLICY, ELIGIBILITY, VALIDATION RESULT AND SUMMARY SCHEMAS
# ==========================================================

class MedicalSourcePolicy(RegistryBaseSchema):
    """Strict medical source governance policy schema."""

    schema_version: str
    fail_closed: Literal[True] = True
    require_https_source_urls: Literal[True] = True
    require_exact_official_domain_match: Literal[True] = True
    allow_only_explicitly_permitted_subdomains: Literal[True] = True
    block_unapproved_subdomains: Literal[True] = True
    require_organization_verification: Literal[True] = True
    require_document_authenticity_verification: Literal[True] = True
    require_publication_metadata: Literal[True] = True
    require_copyright_and_license_verification: Literal[True] = True
    require_usage_permission: Literal[True] = True
    block_unknown_license: Literal[True] = True
    block_missing_usage_permission: Literal[True] = True
    assume_public_access_implies_license: Literal[False] = False
    official_url_alone_grants_eligibility: Literal[False] = False
    require_file_integrity_sha256: Literal[True] = True
    require_clinical_review: Literal[True] = True
    require_human_clinical_reviewer: Literal[True] = True
    max_review_age_days: int = Field(ge=1, le=730)
    block_expired_review: Literal[True] = True
    block_rejected_documents: Literal[True] = True
    block_duplicate_source_ids: Literal[True] = True
    block_duplicate_file_hashes: Literal[True] = True
    block_superseded_documents: Literal[True] = True
    block_withdrawn_documents: Literal[True] = True
    patient_facing_allowed: Literal[False] = False
    clinical_use_allowed: Literal[False] = False
    require_source_citation: Literal[True] = True
    require_medical_limitations_disclosure: Literal[True] = True
    allowed_license_statuses: tuple[LicenseStatus, ...]
    blocked_document_statuses: tuple[DocumentStatus, ...]
    forbidden_reviewer_identifiers: tuple[str, ...]

    @field_validator("schema_version")
    @classmethod
    def validate_schema_ver(cls, value: str) -> str:
        if value not in SUPPORTED_SCHEMA_VERSIONS:
            raise ValueError(f"Unsupported policy schema version: {value}")
        return value

    @field_validator(
        "allowed_license_statuses",
        "blocked_document_statuses",
        "forbidden_reviewer_identifiers",
        mode="before",
    )
    @classmethod
    def validate_tuples(cls, value: object) -> tuple[str, ...]:
        return _parse_str_tuple(value, min_items=1, unique=True)

    @model_validator(mode="after")
    def validate_policy_rules(self) -> MedicalSourcePolicy:
        for lic in self.allowed_license_statuses:
            if lic not in PERMITTED_LICENSE_STATUSES:
                raise ValueError(f"Unsafe license status in policy: {lic}")
        required_blocked = {"CANDIDATE", "PENDING", "REJECTED", "WITHDRAWN", "SUPERSEDED", "EXPIRED"}
        if not required_blocked.issubset(set(self.blocked_document_statuses)):
            raise ValueError("Policy must block all non-approved document statuses.")
        return self


class DocumentIngestionEligibility(RegistryBaseSchema):
    """Fail-closed eligibility decision computed from metadata and policy."""

    source_id: str
    eligible: bool
    ingestion_allowed: bool
    patient_facing_allowed: Literal[False] = False
    clinical_use_allowed: Literal[False] = False
    checks: tuple[tuple[str, bool], ...] = ()
    reasons: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_consistency(self) -> DocumentIngestionEligibility:
        if self.eligible != self.ingestion_allowed:
            raise ValueError("eligible and ingestion_allowed must agree.")
        if self.eligible and self.reasons:
            raise ValueError("Eligible document cannot have blocking reasons.")
        if not self.eligible and not self.reasons:
            raise ValueError("Ineligible document must specify blocking reasons.")
        return self


class RegistryValidationResult(RegistryBaseSchema):
    """Structured result from validating the full medical source registry."""

    valid: bool
    schema_version: str
    organization_count: int = Field(ge=0)
    document_count: int = Field(ge=0)
    eligible_document_count: int = Field(ge=0)
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    eligibilities: tuple[DocumentIngestionEligibility, ...] = ()


class RegistrySummary(RegistryBaseSchema):
    """Read-only summary of registry state, coverage, and safety posture."""

    schema_version: str
    registry_purpose: str
    total_organizations: int = Field(ge=0)
    verified_organizations: int = Field(ge=0)
    pending_organizations: int = Field(ge=0)
    total_documents: int = Field(ge=0)
    eligible_documents: int = Field(ge=0)
    pending_documents: int = Field(ge=0)
    rejected_documents: int = Field(ge=0)
    withdrawn_documents: int = Field(ge=0)
    supported_languages: tuple[str, ...]
    supported_document_formats: tuple[str, ...]
    supported_medical_domains: tuple[str, ...]
    available_domains_with_eligible_docs: tuple[str, ...]
    fail_closed: Literal[True] = True
    clinical_use_allowed: Literal[False] = False
    patient_facing_allowed: Literal[False] = False
