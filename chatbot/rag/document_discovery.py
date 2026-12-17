"""
NutriCare AI - Medical Document Discovery Registry Helpers.

Validates discovered candidate documents against the existing medical source
registry, rejects duplicates, unknown organizations, unsupported languages,
and unsafe URLs, and builds discovery manifests without fabricating metadata.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

from chatbot.rag.collection_schemas import (
    BlockedSourceEntry,
    LicenseVerificationEvidence,
    MedicalDocumentDiscoveryResult,
    UsagePermissionAssessment,
)
from chatbot.rag.organization_verifier import _atomic_write_json
from chatbot.rag.source_config import (
    REGISTRY_SCHEMA_VERSION,
    SUPPORTED_DOCUMENT_FORMATS,
    SUPPORTED_LANGUAGES,
    SUPPORTED_MEDICAL_DOMAINS,
)
from chatbot.rag.source_schemas import (
    MedicalDocumentMetadata,
    MedicalSourceOrganization,
)
from chatbot.rag.source_validator import (
    SourceValidationError,
    validate_source_url,
)


class DiscoveryValidationError(ValueError):
    """Raised when a discovered document candidate fails validation."""


def validate_discovery_candidate(
    candidate: MedicalDocumentDiscoveryResult,
    organizations_by_id: Mapping[str, MedicalSourceOrganization],
) -> MedicalDocumentDiscoveryResult:
    """Validate candidate metadata, organization reference, URLs, language, and domains."""
    org = organizations_by_id.get(candidate.organization_id)
    if org is None:
        raise DiscoveryValidationError(
            f"Unknown organization_id '{candidate.organization_id}' for '{candidate.source_id}'."
        )

    for field_name, url_val in (
        ("source_url", candidate.source_url),
        ("official_document_url", candidate.official_document_url),
    ):
        try:
            validate_source_url(
                url_val,
                allowed_domains=org.allowed_domains,
                field_name=field_name,
            )
        except SourceValidationError as error:
            raise DiscoveryValidationError(str(error)) from None

    if candidate.document_type not in SUPPORTED_DOCUMENT_FORMATS:
        raise DiscoveryValidationError(
            f"Unsupported document_type: {candidate.document_type}"
        )

    if candidate.language not in SUPPORTED_LANGUAGES:
        raise DiscoveryValidationError(
            f"Unsupported language: {candidate.language}"
        )

    for domain in candidate.medical_domains:
        if domain not in SUPPORTED_MEDICAL_DOMAINS:
            raise DiscoveryValidationError(f"Unsupported medical domain: {domain}")
        if domain not in org.supported_medical_domains:
            raise DiscoveryValidationError(
                f"Domain '{domain}' is outside supported domains for organization '{org.organization_id}'."
            )

    return candidate


def validate_discovery_batch(
    candidates: Sequence[MedicalDocumentDiscoveryResult],
    organizations_by_id: Mapping[str, MedicalSourceOrganization],
) -> tuple[
    tuple[MedicalDocumentDiscoveryResult, ...],
    tuple[BlockedSourceEntry, ...],
]:
    """Validate a discovery batch, rejecting duplicates and invalid candidates cleanly."""
    valid: list[MedicalDocumentDiscoveryResult] = []
    blocked: list[BlockedSourceEntry] = []
    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    now_utc = datetime.now(timezone.utc).isoformat()

    for item in candidates:
        reasons: list[str] = []
        if item.source_id in seen_ids:
            reasons.append(f"Duplicate source_id in discovery batch: {item.source_id}")
        if item.source_url in seen_urls:
            reasons.append(f"Duplicate source_url in discovery batch: {item.source_url}")

        try:
            validate_discovery_candidate(item, organizations_by_id)
        except DiscoveryValidationError as error:
            reasons.append(str(error))

        if reasons:
            blocked.append(
                BlockedSourceEntry(
                    source_id=item.source_id,
                    organization_id=item.organization_id,
                    document_title=item.document_title,
                    source_url=item.source_url,
                    reason_category="UNSAFE_URL"
                    if any("url" in r.lower() or "domain" in r.lower() for r in reasons)
                    else "MISSING_METADATA",
                    reasons=tuple(reasons),
                    blocked_at_utc=now_utc,
                )
            )
            continue

        seen_ids.add(item.source_id)
        seen_urls.add(item.source_url)
        valid.append(item)

    return tuple(valid), tuple(blocked)


def discovery_to_pending_registry_record(
    candidate: MedicalDocumentDiscoveryResult,
    license_evidence: LicenseVerificationEvidence,
    usage_permission: UsagePermissionAssessment,
    *,
    source_authenticity_verified: bool = False,
    local_file_path: str | None = None,
    file_sha256: str | None = None,
    document_status: str = "CANDIDATE",
) -> MedicalDocumentMetadata:
    """
    Convert discovery + permission evidence into a pending registry document record.

    Always preserves clinical_review_status='PENDING', ingestion_allowed=False,
    and patient_facing_allowed=False.
    """
    if document_status not in ("CANDIDATE", "PENDING"):
        raise DiscoveryValidationError(
            "Discovered documents must enter registry as CANDIDATE or PENDING."
        )

    usage_verified = (
        usage_permission.download_permission_status == "VERIFIED_ALLOWED"
        and usage_permission.rag_permission_status == "VERIFIED_ALLOWED"
    )
    if usage_verified and license_evidence.license_status not in (
        "OPEN_ACCESS_VERIFIED",
        "CREATIVE_COMMONS_VERIFIED",
        "PUBLIC_DOMAIN_VERIFIED",
        "EXPLICIT_WRITTEN_PERMISSION",
    ):
        usage_verified = False

    limitations = tuple(
        dict.fromkeys((
            *candidate.known_limitations,
            *license_evidence.restrictions,
            *usage_permission.restrictions,
            "Pending qualified human clinical review; not approved for RAG ingestion or patient use.",
        ))
    )

    return MedicalDocumentMetadata(
        source_id=candidate.source_id,
        organization_id=candidate.organization_id,
        document_title=candidate.document_title,
        document_type=candidate.document_type,
        source_url=candidate.source_url,
        official_document_url=candidate.official_document_url,
        publication_date=candidate.publication_date,
        last_updated_date=candidate.last_updated_date,
        document_version=candidate.document_version,
        language=candidate.language,
        medical_domains=candidate.medical_domains,
        target_audience=candidate.target_audience,
        geographic_scope=candidate.geographic_scope,
        local_file_path=local_file_path,
        file_sha256=file_sha256,
        license_status=license_evidence.license_status,
        license_reference=license_evidence.license_reference,
        usage_permission_verified=usage_verified,
        source_authenticity_verified=source_authenticity_verified,
        clinical_review_status="PENDING",
        reviewed_by=None,
        review_date=None,
        next_review_date=None,
        document_status=document_status,
        ingestion_allowed=False,
        patient_facing_allowed=False,
        limitations=limitations,
        notes=candidate.relevance_notes,
    )


def save_discovery_manifest(
    candidates: Sequence[MedicalDocumentDiscoveryResult],
    output_path: Path,
) -> None:
    """Persist discovered medical document candidates to document_discovery_manifest.json."""
    represented = tuple(
        domain
        for domain in SUPPORTED_MEDICAL_DOMAINS
        if any(domain in item.medical_domains for item in candidates)
    )
    missing = tuple(
        domain for domain in SUPPORTED_MEDICAL_DOMAINS if domain not in represented
    )
    payload = {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "automatic_download_granted": False,
        "automatic_ingestion_granted": False,
        "clinical_use_allowed": False,
        "patient_facing_allowed": False,
        "total_discovered": len(candidates),
        "represented_medical_domains": list(represented),
        "missing_medical_domains": list(missing),
        "candidates": [item.model_dump(mode="json") for item in candidates],
    }
    _atomic_write_json(output_path, payload)
