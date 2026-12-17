"""
NutriCare AI - Chunk Provenance, License Inheritance, and Freshness Governance.

Builds ChunkSourceProvenance, ChunkPermissionMetadata, enforces NHS 7-day and
general refresh windows strictly offline, and constructs auditable metadata
packages linking chunks back to raw files, extracted documents, and blocks.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from chatbot.rag.chunking_config import CHUNKING_SCHEMA_VERSION, ChunkingConfig
from chatbot.rag.chunking_schemas import (
    ChunkPermissionMetadata,
    ChunkQualityResult,
    ChunkSourceProvenance,
    FreshnessStatus,
    MedicalSection,
    MedicalTextChunk,
)
from chatbot.rag.collection_schemas import CandidateMedicalDocument
from chatbot.rag.extraction_schemas import ExtractedDocument
from chatbot.rag.source_schemas import (
    MedicalDocumentMetadata,
    MedicalSourceOrganization,
    MedicalSourcePolicy,
)


_REFRESH_DAYS_RE = re.compile(r"(\d+)\s*-?\s*day\s+refresh", re.IGNORECASE)


def parse_refresh_window_days(refresh_requirements: str | None, default_nhs_days: int = 7) -> int | None:
    """Extract explicit day refresh period if required by the source license."""
    if not refresh_requirements:
        return None
    m = _REFRESH_DAYS_RE.search(refresh_requirements)
    if m:
        return max(1, int(m.group(1)))
    if "refresh" in refresh_requirements.lower():
        return default_nhs_days
    return None


def assess_source_freshness(
    *,
    refresh_requirements: str | None,
    downloaded_at_utc: str | None,
    reference_utc: datetime | None = None,
    default_nhs_days: int = 7,
) -> tuple[FreshnessStatus, str | None]:
    """
    Evaluate offline whether a collected source document remains within its
    licensed refresh window (e.g., NHS Open Government Licence 7-day refresh).

    Fail-closed: if a refresh window is specified and download timestamp is missing
    or elapsed, returns ('STALE', reason) without performing any network request.
    """
    ref = reference_utc if reference_utc is not None else datetime.now(timezone.utc)
    if ref.tzinfo is None:
        ref = ref.replace(tzinfo=timezone.utc)

    window_days = parse_refresh_window_days(refresh_requirements, default_nhs_days=default_nhs_days)
    if window_days is None:
        return "FRESH", None

    if not downloaded_at_utc:
        return (
            "STALE",
            f"Refresh policy requires <= {window_days}-day currency, but download timestamp is missing.",
        )

    try:
        dl_dt = datetime.fromisoformat(downloaded_at_utc)
        if dl_dt.tzinfo is None:
            dl_dt = dl_dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return (
            "STALE",
            f"Invalid download timestamp '{downloaded_at_utc}' for {window_days}-day refresh check.",
        )

    age_seconds = (ref - dl_dt).total_seconds()
    if age_seconds < 0:
        return (
            "STALE",
            "Download timestamp is in the future relative to reference clock.",
        )

    age_days = age_seconds / 86400.0
    if age_days > float(window_days):
        return (
            "STALE",
            f"Document snapshot age ({age_days:.2f} days) exceeds {window_days}-day license refresh requirement; offline refresh required.",
        )

    return "FRESH", None


def build_chunk_provenance_and_permissions(
    *,
    registry_doc: MedicalDocumentMetadata,
    organization: MedicalSourceOrganization | None,
    policy: MedicalSourcePolicy,
    extracted_doc: ExtractedDocument,
    extracted_document_sha256: str,
    candidate_meta: CandidateMedicalDocument | None,
    downloaded_at_utc: str | None,
    config: ChunkingConfig | None = None,
    reference_utc: datetime | None = None,
) -> tuple[ChunkSourceProvenance, ChunkPermissionMetadata, tuple[str, ...]]:
    """Construct immutable provenance & permission models preserving all restrictions."""
    cfg = config if config is not None else ChunkingConfig()
    blocking_reasons: list[str] = []

    provenance = ChunkSourceProvenance(
        source_id=registry_doc.source_id,
        organization_id=registry_doc.organization_id,
        document_title=extracted_doc.document_title,
        source_url=registry_doc.source_url,
        official_document_url=registry_doc.official_document_url,
        document_version=registry_doc.document_version,
        publication_date=registry_doc.publication_date,
        last_updated_date=registry_doc.last_updated_date,
        language=registry_doc.language,
        medical_domains=registry_doc.medical_domains,
        target_audience=registry_doc.target_audience,
        geographic_scope=registry_doc.geographic_scope,
        raw_file_sha256=extracted_doc.raw_file_sha256,
        extracted_document_sha256=extracted_document_sha256,
    )

    org_ok = (
        organization is not None
        and organization.organization_status == "ACTIVE"
        and organization.verification_status == "VERIFIED"
        and organization.verification_date is not None
    )
    if not org_ok:
        blocking_reasons.append(
            f"Organization '{registry_doc.organization_id}' is not verified and active."
        )

    if registry_doc.document_status in ("REJECTED", "WITHDRAWN", "SUPERSEDED", "EXPIRED"):
        blocking_reasons.append(
            f"Document status '{registry_doc.document_status}' is blocked."
        )
    if registry_doc.clinical_review_status == "REJECTED" or extracted_doc.clinical_review_status == "REJECTED":
        blocking_reasons.append("Clinically rejected document cannot be chunked.")

    if candidate_meta is not None:
        lic_status = candidate_meta.license_evidence.license_status
        lic_ref = candidate_meta.license_evidence.license_reference
        perm = candidate_meta.usage_permission
        cleaning_perm = bool(
            perm.local_storage_permitted
            and perm.text_extraction_permitted
            and perm.download_permission_status == "VERIFIED_ALLOWED"
        )
        rag_perm = bool(perm.rag_processing_permitted and perm.rag_permission_status == "VERIFIED_ALLOWED")
        storage_perm = bool(perm.local_storage_permitted and perm.indexing_embedding_permitted)
        attr_req = bool(perm.attribution_required)
        attr_text = perm.attribution_text or candidate_meta.license_evidence.attribution_text
        restrictions = tuple(
            dict.fromkeys((
                *extracted_doc.usage_restrictions,
                *candidate_meta.license_evidence.restrictions,
                *perm.restrictions,
            ))
        )
    else:
        lic_status = extracted_doc.license_status
        lic_ref = extracted_doc.license_reference
        cleaning_perm = bool(registry_doc.usage_permission_verified)
        rag_perm = bool(registry_doc.usage_permission_verified)
        storage_perm = bool(registry_doc.usage_permission_verified)
        attr_req = True
        attr_text = extracted_doc.attribution_requirements
        restrictions = tuple(
            dict.fromkeys((*extracted_doc.usage_restrictions, *registry_doc.limitations))
        )

    if lic_status not in policy.allowed_license_statuses or not lic_ref:
        blocking_reasons.append(
            f"License status '{lic_status}' or reference missing/disallowed by policy."
        )
    if not cleaning_perm:
        blocking_reasons.append("Local cleaning/extraction permission is not verified.")
    if not storage_perm or not rag_perm:
        blocking_reasons.append("Derived candidate-review storage or RAG processing permission is not verified.")
    if attr_req and (not attr_text or not attr_text.strip()):
        blocking_reasons.append("Mandatory source attribution text is missing.")

    freshness_status, stale_reason = assess_source_freshness(
        refresh_requirements=extracted_doc.refresh_requirements,
        downloaded_at_utc=downloaded_at_utc,
        reference_utc=reference_utc,
        default_nhs_days=cfg.nhs_refresh_max_age_days,
    )
    if freshness_status == "STALE" and stale_reason:
        blocking_reasons.append(stale_reason)

    can_process = org_ok and len(blocking_reasons) == 0

    perm_meta = ChunkPermissionMetadata(
        license_status=lic_status,
        license_reference=lic_ref,
        attribution_requirements=attr_text,
        usage_restrictions=restrictions,
        refresh_requirements=extracted_doc.refresh_requirements,
        freshness_status=freshness_status,
        cleaning_permitted=cleaning_perm if org_ok and lic_status in policy.allowed_license_statuses else False,
        chunking_permitted=can_process,
        candidate_review_storage_permitted=can_process,
        rag_processing_permitted=rag_perm if can_process else False,
        ingestion_allowed=False,
        patient_facing_allowed=False,
        clinical_use_allowed=False,
    )
    return provenance, perm_meta, tuple(dict.fromkeys(blocking_reasons))


def build_document_chunk_metadata_package(
    *,
    provenance: ChunkSourceProvenance,
    permissions: ChunkPermissionMetadata,
    sections: tuple[MedicalSection, ...],
    chunks: tuple[MedicalTextChunk, ...],
    quality_result: ChunkQualityResult,
    cleaned_output_relpath: str,
    chunks_output_relpath: str,
    config: ChunkingConfig,
) -> dict[str, Any]:
    """Build complete traceable document-level chunk metadata record."""
    return {
        "schema_version": CHUNKING_SCHEMA_VERSION,
        "source_id": provenance.source_id,
        "provenance": provenance.model_dump(mode="json"),
        "permissions": permissions.model_dump(mode="json"),
        "cleaning_version": config.cleaning_version,
        "chunking_version": config.chunking_version,
        "token_estimator_version": config.token_estimator_version,
        "exact_embedding_tokenizer_verified": False,
        "cleaned_candidate_review_path": cleaned_output_relpath,
        "chunks_candidate_review_path": chunks_output_relpath,
        "section_count": len(sections),
        "chunk_count": len(chunks),
        "quality_result": quality_result.model_dump(mode="json"),
        "chunk_index_map": [
            {
                "chunk_id": c.chunk_id,
                "chunk_index": c.chunk_index,
                "section_id": c.section_id,
                "heading_path": list(c.heading_path),
                "original_block_ids": list(c.original_block_ids),
                "estimated_token_count": c.estimated_token_count,
                "chunk_sha256": c.chunk_sha256,
                "quality_status": c.quality_status,
            }
            for c in chunks
        ],
        "clinical_review_status": chunks[0].clinical_review_status if chunks else "PENDING",
        "ingestion_allowed": False,
        "patient_facing_allowed": False,
        "clinical_use_allowed": False,
    }
