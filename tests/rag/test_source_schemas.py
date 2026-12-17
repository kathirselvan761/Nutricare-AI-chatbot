"""Automated tests for NutriCare AI medical source Pydantic schemas."""

from __future__ import annotations

import hashlib
from datetime import date

import pytest
from pydantic import ValidationError

from chatbot.rag.source_schemas import (
    DocumentIngestionEligibility,
    DocumentReviewStatusInfo,
    MedicalDocumentMetadata,
    MedicalSourceOrganization,
    SourceVerificationRecord,
    UsagePermissionStatus,
)


VALID_SHA256 = hashlib.sha256(b"synthetic-guideline").hexdigest()


def _candidate_org_payload(**overrides):
    data = {
        "organization_id": "who",
        "organization_name": "World Health Organization",
        "official_website": "https://www.who.int",
        "allowed_domains": ["who.int", "www.who.int"],
        "country_or_region": "Global",
        "organization_type": "international_health_agency",
        "supported_medical_domains": ["general_nutrition", "diabetes"],
        "organization_status": "CANDIDATE",
        "verification_status": "PENDING",
        "verification_date": None,
        "verification_notes": "Candidate pending verification.",
    }
    data.update(overrides)
    return data


def _pending_doc_payload(**overrides):
    data = {
        "source_id": "who_diabetes_guide_001",
        "organization_id": "who",
        "document_title": "Synthetic Candidate Diabetes Nutrition Guide",
        "document_type": "pdf",
        "source_url": "https://www.who.int/publications/diabetes-guide.pdf",
        "official_document_url": "https://www.who.int/publications/diabetes-guide",
        "publication_date": None,
        "last_updated_date": None,
        "document_version": None,
        "language": "en",
        "medical_domains": ["diabetes", "general_nutrition"],
        "target_audience": "medical_education_rag",
        "geographic_scope": "Global",
        "local_file_path": None,
        "file_sha256": None,
        "license_status": "UNKNOWN",
        "license_reference": None,
        "usage_permission_verified": False,
        "source_authenticity_verified": False,
        "clinical_review_status": "PENDING",
        "reviewed_by": None,
        "review_date": None,
        "next_review_date": None,
        "document_status": "CANDIDATE",
        "ingestion_allowed": False,
        "patient_facing_allowed": False,
        "limitations": ["Candidate record only; not clinically reviewed."],
        "notes": "Pending verification.",
    }
    data.update(overrides)
    return data


def test_valid_candidate_organization():
    org = MedicalSourceOrganization(**_candidate_org_payload())
    assert org.organization_id == "who"
    assert org.verification_status == "PENDING"
    assert org.verification_date is None
    assert org.allowed_domains == ("who.int", "www.who.int")


def test_valid_pending_document_allows_missing_verification_metadata():
    doc = MedicalDocumentMetadata(**_pending_doc_payload())
    assert doc.source_id == "who_diabetes_guide_001"
    assert doc.document_status == "CANDIDATE"
    assert doc.ingestion_allowed is False
    assert doc.patient_facing_allowed is False
    assert doc.publication_date is None
    assert doc.reviewed_by is None


@pytest.mark.parametrize(
    "missing_field",
    [
        "source_id",
        "organization_id",
        "document_title",
        "document_type",
        "source_url",
        "official_document_url",
        "language",
        "medical_domains",
        "target_audience",
        "geographic_scope",
    ],
)
def test_missing_required_document_fields_rejected(missing_field):
    payload = _pending_doc_payload()
    del payload[missing_field]
    with pytest.raises(ValidationError):
        MedicalDocumentMetadata(**payload)


def test_unexpected_fields_rejected():
    with pytest.raises(ValidationError):
        MedicalSourceOrganization(
            **_candidate_org_payload(auto_approve=True)
        )
    with pytest.raises(ValidationError):
        MedicalDocumentMetadata(
            **_pending_doc_payload(extra_flag="unexpected")
        )


@pytest.mark.parametrize(
    "bad_date",
    [
        "2026/01/15",
        "15-01-2026",
        "2026-02-30",
        "not-a-date",
        1700000000,
    ],
)
def test_invalid_dates_rejected(bad_date):
    with pytest.raises(ValidationError):
        MedicalDocumentMetadata(
            **_pending_doc_payload(publication_date=bad_date)
        )


def test_chronological_date_contradictions_rejected():
    with pytest.raises(ValidationError):
        MedicalDocumentMetadata(
            **_pending_doc_payload(
                publication_date="2026-05-10",
                last_updated_date="2026-05-01",
            )
        )
    with pytest.raises(ValidationError):
        MedicalDocumentMetadata(
            **_pending_doc_payload(
                review_date="2026-05-10",
                next_review_date="2026-05-10",
            )
        )


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://www.who.int/guide.pdf",
        "file:///C:/guide.pdf",
        "javascript:alert(1)",
        "https://user:pass@www.who.int/guide.pdf",
        "https://www.who.int:8443/guide.pdf",
        "https://localhost/guide.pdf",
        "https://127.0.0.1/guide.pdf",
    ],
)
def test_invalid_urls_rejected_in_schema(bad_url):
    with pytest.raises(ValidationError):
        MedicalDocumentMetadata(**_pending_doc_payload(source_url=bad_url))


@pytest.mark.parametrize(
    "bad_id",
    ["", "W", "WHO", "who guide", "who/guide", "../bad"],
)
def test_invalid_identifiers_rejected(bad_id):
    with pytest.raises(ValidationError):
        MedicalSourceOrganization(**_candidate_org_payload(organization_id=bad_id))
    with pytest.raises(ValidationError):
        MedicalDocumentMetadata(**_pending_doc_payload(source_id=bad_id))


@pytest.mark.parametrize(
    "field_name, bad_value",
    [
        ("document_type", "docx"),
        ("language", "tanglish"),
        ("language", "fr"),
        ("license_status", "FREE_DOWNLOAD"),
        ("clinical_review_status", "SELF_APPROVED"),
        ("document_status", "PUBLISHED"),
        ("medical_domains", ["astrology"]),
    ],
)
def test_invalid_status_domain_and_language_values_rejected(field_name, bad_value):
    with pytest.raises(ValidationError):
        MedicalDocumentMetadata(**_pending_doc_payload(**{field_name: bad_value}))


@pytest.mark.parametrize(
    "field_name, coerced_value",
    [
        ("usage_permission_verified", 1),
        ("usage_permission_verified", "true"),
        ("ingestion_allowed", 0),
        ("patient_facing_allowed", "false"),
        ("document_title", 12345),
        ("medical_domains", "diabetes"),
    ],
)
def test_unsafe_type_coercion_rejected(field_name, coerced_value):
    with pytest.raises(ValidationError):
        MedicalDocumentMetadata(**_pending_doc_payload(**{field_name: coerced_value}))


def test_contradictory_approval_and_verification_flags_rejected():
    # Pending org cannot carry fabricated verification_date or ACTIVE status.
    with pytest.raises(ValidationError):
        MedicalSourceOrganization(
            **_candidate_org_payload(
                verification_status="PENDING",
                verification_date="2026-01-01",
            )
        )
    with pytest.raises(ValidationError):
        MedicalSourceOrganization(
            **_candidate_org_payload(
                organization_status="ACTIVE",
                verification_status="PENDING",
            )
        )

    # Unverified document cannot claim APPROVED or ingestion_allowed=True.
    with pytest.raises(ValidationError):
        MedicalDocumentMetadata(
            **_pending_doc_payload(document_status="APPROVED")
        )
    with pytest.raises(ValidationError):
        MedicalDocumentMetadata(
            **_pending_doc_payload(ingestion_allowed=True)
        )
    with pytest.raises(ValidationError):
        MedicalDocumentMetadata(
            **_pending_doc_payload(
                usage_permission_verified=True,
                license_status="UNKNOWN",
            )
        )
    with pytest.raises(ValidationError):
        MedicalDocumentMetadata(
            **_pending_doc_payload(
                clinical_review_status="APPROVED",
                reviewed_by="gemini",
                review_date="2026-01-01",
                next_review_date="2027-01-01",
            )
        )
    with pytest.raises(ValidationError):
        MedicalDocumentMetadata(
            **_pending_doc_payload(patient_facing_allowed=True)
        )


def test_status_subschemas_enforce_consistency():
    with pytest.raises(ValidationError):
        SourceVerificationRecord(status="PENDING", verified_at=date(2026, 1, 1))
    with pytest.raises(ValidationError):
        DocumentReviewStatusInfo(
            clinical_review_status="APPROVED",
            reviewed_by=None,
        )
    with pytest.raises(ValidationError):
        UsagePermissionStatus(
            license_status="ALL_RIGHTS_RESERVED",
            usage_permission_verified=True,
            permission_state="VERIFIED_ALLOWED",
        )


def test_immutability_of_validated_objects():
    org = MedicalSourceOrganization(**_candidate_org_payload())
    doc = MedicalDocumentMetadata(**_pending_doc_payload())
    eligibility = DocumentIngestionEligibility(
        source_id=doc.source_id,
        eligible=False,
        ingestion_allowed=False,
        reasons=("Pending verification.",),
    )

    with pytest.raises(ValidationError):
        org.verification_status = "VERIFIED"  # type: ignore[misc]
    with pytest.raises(ValidationError):
        doc.ingestion_allowed = True  # type: ignore[misc]
    with pytest.raises(ValidationError):
        eligibility.eligible = True  # type: ignore[misc]
    assert isinstance(doc.medical_domains, tuple)
    assert isinstance(org.allowed_domains, tuple)
