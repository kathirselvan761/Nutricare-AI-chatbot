"""Automated tests for NutriCare AI medical document collection schemas."""

from __future__ import annotations

import hashlib
from datetime import date

import pytest
from pydantic import ValidationError

from chatbot.rag.collection_schemas import (
    CandidateMedicalDocument,
    ClinicalReviewQueueEntry,
    LicenseVerificationEvidence,
    MedicalDocumentDiscoveryResult,
    OrganizationVerificationEvidence,
    UsagePermissionAssessment,
)


def _valid_org_evidence(**overrides):
    data = {
        "organization_id": "who",
        "organization_name": "World Health Organization",
        "official_website": "https://www.who.int",
        "official_hostname": "who.int",
        "verified_subdomains": ["www.who.int"],
        "organization_type": "international_health_agency",
        "geographic_scope": "Global",
        "medical_knowledge_relevance": "Authoritative nutrition and NCD guidance.",
        "publisher_identity_verified": True,
        "evidence_urls": ["https://www.who.int/about"],
        "verification_status": "VERIFIED",
        "verification_date": "2026-12-17",
        "verification_limitations": ["Official domain verified only; individual docs separate."],
        "notes": "Verified from official WHO page.",
    }
    data.update(overrides)
    return data


def _valid_discovery(**overrides):
    data = {
        "source_id": "who_healthy_diet_fact",
        "organization_id": "who",
        "document_title": "Healthy diet",
        "document_type": "html",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
        "official_document_url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
        "publication_date": "2020-04-29",
        "last_updated_date": "2020-04-29",
        "document_version": None,
        "language": "en",
        "medical_domains": ["general_nutrition", "ncd_prevention"],
        "target_audience": "general_public_education",
        "geographic_scope": "Global",
        "license_reference": None,
        "license_status": "UNKNOWN",
        "usage_permission_status": "PENDING",
        "discovery_date": "2026-12-17",
        "relevance_notes": "WHO healthy diet recommendations.",
        "known_limitations": ["Pending copyright verification."],
    }
    data.update(overrides)
    return data


def test_organization_verification_evidence_validations():
    ev = OrganizationVerificationEvidence(**_valid_org_evidence())
    assert ev.verification_status == "VERIFIED"
    assert ev.verified_subdomains == ("www.who.int",)

    # Pending evidence cannot have verification_date
    with pytest.raises(ValidationError):
        OrganizationVerificationEvidence(
            **_valid_org_evidence(
                verification_status="PENDING",
                publisher_identity_verified=False,
                evidence_urls=[],
                verification_date="2026-12-17",
            )
        )

    # Verified evidence requires evidence_urls and date
    with pytest.raises(ValidationError):
        OrganizationVerificationEvidence(
            **_valid_org_evidence(evidence_urls=[])
        )

    # Cross-domain subdomain rejected
    with pytest.raises(ValidationError):
        OrganizationVerificationEvidence(
            **_valid_org_evidence(verified_subdomains=["who.int.attacker.example"])
        )


def test_candidate_document_and_permission_schemas():
    disc = MedicalDocumentDiscoveryResult(**_valid_discovery())
    lic = LicenseVerificationEvidence(
        source_id=disc.source_id,
        license_status="PUBLIC_DOMAIN_VERIFIED",
        license_reference="U.S. Government Public Domain",
        license_evidence_url="https://www.who.int/about/policies/publishing/copyright",
        verified_date=date(2026, 12, 17),
        attribution_text="Source: WHO",
        commercial_use_allowed=True,
        redistribution_allowed=True,
    )
    perm = UsagePermissionAssessment(
        source_id=disc.source_id,
        public_reading_permitted=True,
        local_download_permitted=True,
        local_storage_permitted=True,
        text_extraction_permitted=True,
        indexing_embedding_permitted=True,
        rag_processing_permitted=True,
        quotation_permitted=True,
        redistribution_permitted=True,
        commercial_use_permitted=True,
        download_permission_status="VERIFIED_ALLOWED",
        rag_permission_status="VERIFIED_ALLOWED",
        attribution_required=True,
        attribution_text="Source: WHO",
    )
    cand = CandidateMedicalDocument(
        discovery=disc,
        license_evidence=lic,
        usage_permission=perm,
        source_authenticity_verified=True,
    )
    assert cand.clinical_review_status == "PENDING"
    assert cand.ingestion_allowed is False
    assert cand.patient_facing_allowed is False

    # Cannot approve ingestion or clinical review via CandidateMedicalDocument
    with pytest.raises(ValidationError):
        CandidateMedicalDocument(
            discovery=disc,
            license_evidence=lic,
            usage_permission=perm,
            ingestion_allowed=True,  # type: ignore[arg-type]
        )
    with pytest.raises(ValidationError):
        CandidateMedicalDocument(
            discovery=disc,
            license_evidence=lic,
            usage_permission=perm,
            clinical_review_status="APPROVED",  # type: ignore[arg-type]
        )


def test_usage_permission_contradictions_and_extra_fields_rejected():
    with pytest.raises(ValidationError):
        UsagePermissionAssessment(
            source_id="who_doc_001",
            local_download_permitted=False,
            local_storage_permitted=True,
            download_permission_status="VERIFIED_ALLOWED",
            attribution_text="Source",
        )
    with pytest.raises(ValidationError):
        UsagePermissionAssessment(
            source_id="who_doc_001",
            text_extraction_permitted=True,
            indexing_embedding_permitted=False,
            rag_processing_permitted=True,
            rag_permission_status="VERIFIED_ALLOWED",
        )
    with pytest.raises(ValidationError):
        MedicalDocumentDiscoveryResult(**_valid_discovery(unexpected="bad"))


def test_clinical_review_queue_entry_immutability_and_safety():
    digest = hashlib.sha256(b"sample").hexdigest()
    entry = ClinicalReviewQueueEntry(
        source_id="who_healthy_diet_fact",
        organization_id="who",
        document_title="Healthy diet",
        local_file_path="raw/who_healthy_diet_fact.html",
        file_sha256=digest,
        language="en",
        medical_domains=("general_nutrition",),
        license_status="PUBLIC_DOMAIN_VERIFIED",
        license_reference="Public Domain",
        download_permission_status="VERIFIED_ALLOWED",
        rag_permission_status="VERIFIED_ALLOWED",
        queued_at_utc="2026-12-17T00:00:00+00:00",
        review_checklist=("Verify currency",),
    )
    assert entry.clinical_review_status == "PENDING"
    assert entry.ingestion_allowed is False
    assert entry.patient_facing_allowed is False
    with pytest.raises(ValidationError):
        entry.ingestion_allowed = True  # type: ignore[misc]
