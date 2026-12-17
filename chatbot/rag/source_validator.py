"""
NutriCare AI - Medical Source Validator.

Offline, fail-closed validator for medical source organizations,
official HTTPS URLs, local filesystem safety, SHA256 file integrity,
copyright/license verification, clinical review currency, duplicate
protection, and independent ingestion eligibility computation.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from chatbot.rag.source_config import (
    DOCUMENT_FORMAT_EXTENSIONS,
    MEDICAL_KB_DIR,
    SUPPORTED_DOCUMENT_EXTENSIONS,
    SUPPORTED_DOCUMENT_FORMATS,
    SUPPORTED_DOCUMENT_TYPES,
    SUPPORTED_LANGUAGES,
    SUPPORTED_MEDICAL_DOMAINS,
    SourceConfigError,
    resolve_safe_path,
    validate_https_url,
)
from chatbot.rag.source_schemas import (
    DocumentIngestionEligibility,
    MedicalDocumentMetadata,
    MedicalSourceOrganization,
    MedicalSourcePolicy,
    RegistryValidationResult,
)


_ORG_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_SOURCE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{2,63}$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class SourceValidationError(ValueError):
    """Raised when medical source validation fails."""


def validate_organization_id(organization_id: object) -> str:
    """Validate an organization identifier."""
    if not isinstance(organization_id, str):
        raise SourceValidationError("organization_id must be a string.")
    trimmed = organization_id.strip()
    if not _ORG_ID_RE.fullmatch(trimmed):
        raise SourceValidationError("Invalid organization_id format.")
    return trimmed


def validate_source_id(source_id: object) -> str:
    """Validate a document source identifier."""
    if not isinstance(source_id, str):
        raise SourceValidationError("source_id must be a string.")
    trimmed = source_id.strip()
    if not _SOURCE_ID_RE.fullmatch(trimmed):
        raise SourceValidationError("Invalid source_id format.")
    return trimmed


def validate_source_url(
    url: object,
    allowed_domains: Sequence[str] | frozenset[str] | None = None,
    *,
    field_name: str = "source_url",
) -> str:
    """Validate an official HTTPS URL offline without network calls."""
    try:
        domains = tuple(allowed_domains) if allowed_domains is not None else None
        return validate_https_url(
            url,
            allowed_domains=domains,
            field_name=field_name,
        )
    except SourceConfigError as error:
        raise SourceValidationError(str(error)) from None


def validate_document_format(
    document_type: str,
    local_file_path: str | None = None,
) -> bool:
    """Validate supported document type and matching local file extension."""
    if document_type not in SUPPORTED_DOCUMENT_TYPES:
        raise SourceValidationError(
            f"Unsupported document_type: {document_type}"
        )

    if local_file_path is not None:
        suffix = Path(local_file_path).suffix.lower()
        if suffix not in SUPPORTED_DOCUMENT_EXTENSIONS:
            raise SourceValidationError(
                f"Unsupported document file extension: {suffix or '<none>'}"
            )
        if document_type in SUPPORTED_DOCUMENT_FORMATS:
            allowed_exts = DOCUMENT_FORMAT_EXTENSIONS[document_type]
            if suffix not in allowed_exts:
                raise SourceValidationError(
                    f"File extension '{suffix}' does not match document_type '{document_type}'."
                )

    return True


def validate_supported_language(language: object) -> bool:
    """Verify the document uses an approved official document language."""
    if not isinstance(language, str) or language not in SUPPORTED_LANGUAGES:
        raise SourceValidationError(
            f"Unsupported medical document language: {language!r}"
        )
    return True


def validate_sha256_format(digest: object) -> str:
    """Validate a 64-character hex SHA256 digest string."""
    if not isinstance(digest, str):
        raise SourceValidationError("file_sha256 must be a string.")
    trimmed = digest.strip()
    if not _SHA256_RE.fullmatch(trimmed):
        raise SourceValidationError("Invalid SHA256 digest format.")
    return trimmed.lower()


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA256 digest for an existing file in streaming chunks."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_local_file_integrity(
    local_file_path: str | None,
    expected_sha256: str | None,
    *,
    document_type: str | None = None,
    allowed_root: Path = MEDICAL_KB_DIR,
) -> tuple[bool, tuple[str, ...]]:
    """
    Validate safe path containment, format, existence, and SHA256 integrity.

    Returns (passed, reasons) without raising on missing/mismatched files so
    eligibility calculation remains fail-closed and diagnostic.
    """
    reasons: list[str] = []

    if not local_file_path:
        reasons.append("local_file_path is missing.")
    if not expected_sha256:
        reasons.append("file_sha256 is missing.")
    if reasons:
        return False, tuple(reasons)

    try:
        normalized_digest = validate_sha256_format(expected_sha256)
    except SourceValidationError as error:
        return False, (str(error),)

    try:
        resolved = resolve_safe_path(
            local_file_path,
            allowed_root=allowed_root,
            allow_absolute=False,
        )
    except SourceConfigError as error:
        return False, (str(error),)

    if document_type is not None:
        try:
            validate_document_format(document_type, local_file_path)
        except SourceValidationError as error:
            return False, (str(error),)
    elif resolved.suffix.lower() not in SUPPORTED_DOCUMENT_EXTENSIONS:
        return False, (
            f"Unsupported local file extension: {resolved.suffix or '<none>'}",
        )

    if not resolved.is_file():
        return False, (f"Document file does not exist: {local_file_path}",)

    actual_digest = compute_file_sha256(resolved)
    if not hmac.compare_digest(actual_digest, normalized_digest):
        return False, ("File SHA256 integrity mismatch.",)

    return True, ()


def is_review_expired(
    document: MedicalDocumentMetadata,
    policy: MedicalSourcePolicy,
    *,
    reference_date: date | None = None,
) -> tuple[bool, str | None]:
    """Return (expired, reason) evaluating review currency against reference_date."""
    ref_date = reference_date if reference_date is not None else date.today()

    if document.review_date is None:
        return True, "review_date is missing."
    if document.next_review_date is None:
        return True, "next_review_date is missing."
    if document.review_date > ref_date:
        return True, "review_date cannot be in the future."
    if document.next_review_date <= ref_date:
        return True, "Clinical review has expired (next_review_date reached)."

    age_days = (ref_date - document.review_date).days
    if age_days > policy.max_review_age_days:
        return (
            True,
            f"Clinical review age ({age_days} days) exceeds policy maximum ({policy.max_review_age_days} days).",
        )

    return False, None


def _reviewer_is_human(
    reviewed_by: str | None,
    policy: MedicalSourcePolicy,
) -> bool:
    """Reject empty or automated/AI reviewer identifiers."""
    if not reviewed_by or not reviewed_by.strip():
        return False
    tokens = {
        part
        for part in re.split(r"[^a-z0-9]+", reviewed_by.strip().lower())
        if part
    }
    forbidden = {token.lower() for token in policy.forbidden_reviewer_identifiers}
    if reviewed_by.strip().lower() in forbidden:
        return False
    return not bool(tokens & forbidden)


def validate_clinical_review(
    document: MedicalDocumentMetadata,
    policy: MedicalSourcePolicy,
    *,
    reference_date: date | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Validate clinical review status, qualified human reviewer, and expiration."""
    reasons: list[str] = []

    if document.clinical_review_status != "APPROVED":
        reasons.append(
            f"clinical_review_status is '{document.clinical_review_status}', expected 'APPROVED'."
        )

    if not _reviewer_is_human(document.reviewed_by, policy):
        reasons.append("Valid qualified human reviewed_by is required.")

    expired, reason = is_review_expired(
        document,
        policy,
        reference_date=reference_date,
    )
    if expired and reason:
        reasons.append(reason)

    return len(reasons) == 0, tuple(reasons)


def validate_license_and_usage(
    document: MedicalDocumentMetadata,
    policy: MedicalSourcePolicy,
) -> tuple[bool, tuple[str, ...]]:
    """Validate copyright license status, reference, and verified usage permission."""
    reasons: list[str] = []

    if document.license_status not in policy.allowed_license_statuses:
        reasons.append(
            f"License status '{document.license_status}' is not approved for RAG ingestion."
        )
    if not document.license_reference:
        reasons.append("license_reference is required.")
    if document.usage_permission_verified is not True:
        reasons.append("usage_permission_verified must be True.")

    return len(reasons) == 0, tuple(reasons)


def _check_organization_and_urls(
    document: MedicalDocumentMetadata,
    organization: MedicalSourceOrganization | None,
) -> tuple[bool, bool, bool, list[str]]:
    """Verify organization approval, document URLs, and supported domain alignment."""
    reasons: list[str] = []

    if organization is None:
        reasons.append(
            f"Referenced organization '{document.organization_id}' does not exist."
        )
        return False, False, False, reasons

    org_ok = (
        organization.organization_status == "ACTIVE"
        and organization.verification_status == "VERIFIED"
        and organization.verification_date is not None
    )
    if not org_ok:
        reasons.append(
            f"Organization '{organization.organization_id}' is not verified/active "
            f"(status={organization.organization_status}, verification={organization.verification_status})."
        )

    urls_ok = True
    for field_name, url_val in (
        ("source_url", document.source_url),
        ("official_document_url", document.official_document_url),
    ):
        try:
            validate_source_url(
                url_val,
                allowed_domains=organization.allowed_domains,
                field_name=field_name,
            )
        except SourceValidationError as error:
            urls_ok = False
            reasons.append(str(error))

    domains_ok = bool(document.medical_domains) and all(
        domain in SUPPORTED_MEDICAL_DOMAINS
        and domain in organization.supported_medical_domains
        for domain in document.medical_domains
    )
    if not domains_ok:
        reasons.append(
            "Document medical_domains must be valid and authorized for organization."
        )

    return org_ok, urls_ok, domains_ok, reasons


def evaluate_document_eligibility(
    document: MedicalDocumentMetadata | Mapping[str, Any],
    organization: MedicalSourceOrganization | None,
    policy: MedicalSourcePolicy,
    *,
    allowed_root: Path = MEDICAL_KB_DIR,
    reference_date: date | None = None,
    duplicate_source_ids: set[str] | frozenset[str] = frozenset(),
    duplicate_hashes: set[str] | frozenset[str] = frozenset(),
) -> DocumentIngestionEligibility:
    """
    Independently compute document ingestion eligibility from metadata and policy.

    Fail-closed: never trusts `ingestion_allowed=True` without verifying every
    policy, authenticity, license, clinical review, and file integrity rule.
    """
    if isinstance(document, Mapping):
        raw_id = str(document.get("source_id", "<unknown>")).strip() or "<unknown>"
        try:
            doc = MedicalDocumentMetadata(**document)
        except ValidationError as error:
            return DocumentIngestionEligibility(
                source_id=raw_id,
                eligible=False,
                ingestion_allowed=False,
                checks=(("schema_valid", False),),
                reasons=(f"Schema validation failed: {error.errors()[0]['msg']}",),
            )
    elif isinstance(document, MedicalDocumentMetadata):
        doc = document
    else:
        return DocumentIngestionEligibility(
            source_id="<invalid>",
            eligible=False,
            ingestion_allowed=False,
            checks=(("schema_valid", False),),
            reasons=("Document must be MedicalDocumentMetadata or mapping.",),
        )

    reasons: list[str] = []

    org_ok, urls_ok, domains_ok, org_reasons = _check_organization_and_urls(
        doc,
        organization,
    )
    reasons.extend(org_reasons)

    format_ok = True
    try:
        validate_document_format(doc.document_type, doc.local_file_path)
    except SourceValidationError as error:
        format_ok = False
        reasons.append(str(error))

    language_ok = True
    try:
        validate_supported_language(doc.language)
    except SourceValidationError as error:
        language_ok = False
        reasons.append(str(error))

    pub_ok = doc.publication_date is not None and bool(doc.document_version)
    if not pub_ok:
        reasons.append("publication_date and document_version are required.")

    auth_ok = doc.source_authenticity_verified is True
    if not auth_ok:
        reasons.append("source_authenticity_verified must be True.")

    license_ok, lic_reasons = validate_license_and_usage(doc, policy)
    reasons.extend(lic_reasons)

    review_ok, rev_reasons = validate_clinical_review(
        doc,
        policy,
        reference_date=reference_date,
    )
    reasons.extend(rev_reasons)

    integrity_ok, int_reasons = validate_local_file_integrity(
        doc.local_file_path,
        doc.file_sha256,
        document_type=doc.document_type,
        allowed_root=allowed_root,
    )
    reasons.extend(int_reasons)

    status_ok = (
        doc.document_status == "APPROVED"
        and doc.document_status not in policy.blocked_document_statuses
    )
    if not status_ok:
        reasons.append(
            f"document_status '{doc.document_status}' is blocked from ingestion."
        )

    patient_ok = (
        doc.patient_facing_allowed is False
        and policy.patient_facing_allowed is False
        and policy.clinical_use_allowed is False
    )
    if not patient_ok:
        reasons.append("Patient-facing and clinical usage must remain disabled.")

    no_dup_id = doc.source_id not in duplicate_source_ids
    if not no_dup_id:
        reasons.append(f"Duplicate source_id detected: {doc.source_id}")

    no_dup_hash = (
        doc.file_sha256 is None or doc.file_sha256 not in duplicate_hashes
    )
    if not no_dup_hash:
        reasons.append("Duplicate file_sha256 detected across registry documents.")

    opt_in_ok = doc.ingestion_allowed is True
    if not opt_in_ok:
        reasons.append("Document ingestion_allowed flag is False.")

    checks = (
        ("organization_verified", org_ok),
        ("urls_official_https", urls_ok),
        ("medical_domains_valid", domains_ok),
        ("document_format_supported", format_ok),
        ("language_supported", language_ok),
        ("publication_metadata_present", pub_ok),
        ("source_authenticity_verified", auth_ok),
        ("license_and_usage_verified", license_ok),
        ("clinical_review_valid", review_ok),
        ("file_integrity_verified", integrity_ok),
        ("document_status_approved", status_ok),
        ("patient_facing_disabled", patient_ok),
        ("unique_source_id", no_dup_id),
        ("unique_file_hash", no_dup_hash),
        ("ingestion_flag_enabled", opt_in_ok),
    )

    eligible = all(flag for _, flag in checks)
    return DocumentIngestionEligibility(
        source_id=doc.source_id,
        eligible=eligible,
        ingestion_allowed=eligible,
        checks=checks,
        reasons=tuple(reasons),
    )


def validate_registry_records(
    organizations: Sequence[MedicalSourceOrganization],
    documents: Sequence[MedicalDocumentMetadata],
    policy: MedicalSourcePolicy,
    *,
    schema_version: str = "1.0.0",
    allowed_root: Path = MEDICAL_KB_DIR,
    reference_date: date | None = None,
) -> RegistryValidationResult:
    """Validate all organizations, documents, duplicates, and eligibilities."""
    errors: list[str] = []
    warnings: list[str] = []

    org_map: dict[str, MedicalSourceOrganization] = {}
    for org in organizations:
        if org.organization_id in org_map:
            errors.append(
                f"Duplicate organization_id: {org.organization_id}"
            )
        else:
            org_map[org.organization_id] = org

    seen_doc_ids: set[str] = set()
    dup_doc_ids: set[str] = set()
    seen_hashes: set[str] = set()
    dup_hashes: set[str] = set()

    for doc in documents:
        if doc.source_id in seen_doc_ids:
            dup_doc_ids.add(doc.source_id)
            errors.append(f"Duplicate source_id: {doc.source_id}")
        seen_doc_ids.add(doc.source_id)

        if doc.file_sha256:
            if doc.file_sha256 in seen_hashes:
                dup_hashes.add(doc.file_sha256)
                errors.append(
                    f"Duplicate file_sha256: {doc.file_sha256}"
                )
            seen_hashes.add(doc.file_sha256)

        if doc.organization_id not in org_map:
            errors.append(
                f"Document '{doc.source_id}' references unknown organization '{doc.organization_id}'."
            )

    eligibilities: list[DocumentIngestionEligibility] = []
    for doc in documents:
        org = org_map.get(doc.organization_id)
        decision = evaluate_document_eligibility(
            doc,
            org,
            policy,
            allowed_root=allowed_root,
            reference_date=reference_date,
            duplicate_source_ids=dup_doc_ids,
            duplicate_hashes=dup_hashes,
        )
        eligibilities.append(decision)
        if not decision.eligible:
            warnings.append(
                f"Document '{doc.source_id}' ineligible: {'; '.join(decision.reasons)}"
            )

    eligible_count = sum(1 for item in eligibilities if item.eligible)
    return RegistryValidationResult(
        valid=len(errors) == 0,
        schema_version=schema_version,
        organization_count=len(organizations),
        document_count=len(documents),
        eligible_document_count=eligible_count,
        errors=tuple(errors),
        warnings=tuple(warnings),
        eligibilities=tuple(eligibilities),
    )
