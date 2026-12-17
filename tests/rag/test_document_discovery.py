"""Automated tests for NutriCare AI medical document discovery validation."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from chatbot.rag.collection_schemas import (
    LicenseVerificationEvidence,
    MedicalDocumentDiscoveryResult,
    UsagePermissionAssessment,
)
from chatbot.rag.document_discovery import (
    DiscoveryValidationError,
    discovery_to_pending_registry_record,
    validate_discovery_batch,
    validate_discovery_candidate,
)
from chatbot.rag.source_schemas import MedicalSourceOrganization


def _orgs():
    who = MedicalSourceOrganization(
        organization_id="who",
        organization_name="World Health Organization",
        official_website="https://www.who.int",
        allowed_domains=["who.int", "www.who.int"],
        country_or_region="Global",
        organization_type="international_health_agency",
        supported_medical_domains=["general_nutrition", "diabetes"],
        organization_status="CANDIDATE",
        verification_status="PENDING",
    )
    return {"who": who}


def _candidate(**overrides) -> MedicalDocumentDiscoveryResult:
    data = {
        "source_id": "who_diabetes_diet_01",
        "organization_id": "who",
        "document_title": "WHO Healthy Diet Guidance",
        "document_type": "pdf",
        "source_url": "https://www.who.int/docs/diet.pdf",
        "official_document_url": "https://www.who.int/publications/diet",
        "publication_date": date(2024, 1, 1),
        "last_updated_date": None,
        "document_version": None,
        "language": "en",
        "medical_domains": ["general_nutrition"],
        "target_audience": "general_public_education",
        "geographic_scope": "Global",
        "license_reference": None,
        "license_status": "UNKNOWN",
        "usage_permission_status": "PENDING",
        "discovery_date": date(2026, 12, 17),
        "relevance_notes": "Core healthy diet reference.",
        "known_limitations": ["Pending license verification."],
    }
    data.update(overrides)
    return MedicalDocumentDiscoveryResult(**data)


def test_valid_candidate_metadata_and_pending_conversion():
    orgs = _orgs()
    cand = _candidate()
    assert validate_discovery_candidate(cand, orgs) == cand

    lic = LicenseVerificationEvidence(source_id=cand.source_id)
    perm = UsagePermissionAssessment(source_id=cand.source_id)
    reg_record = discovery_to_pending_registry_record(cand, lic, perm)

    assert reg_record.clinical_review_status == "PENDING"
    assert reg_record.ingestion_allowed is False
    assert reg_record.patient_facing_allowed is False
    assert reg_record.document_status == "CANDIDATE"


def test_unknown_organization_and_domain_mismatch_rejected():
    orgs = _orgs()
    cand_unknown_org = _candidate(organization_id="unknown_org")
    with pytest.raises(DiscoveryValidationError, match="Unknown organization_id"):
        validate_discovery_candidate(cand_unknown_org, orgs)

    cand_bad_domain = _candidate(medical_domains=["pcos"])
    with pytest.raises(DiscoveryValidationError, match="outside supported domains"):
        validate_discovery_candidate(cand_bad_domain, orgs)


def test_unsupported_language_and_invalid_urls_rejected():
    with pytest.raises(ValidationError):
        _candidate(language="tanglish")
    with pytest.raises(ValidationError):
        _candidate(source_url="http://www.who.int/docs/diet.pdf")

    orgs = _orgs()
    cand_spoof = _candidate(source_url="https://who.int.attacker.example/diet.pdf")
    with pytest.raises(DiscoveryValidationError):
        validate_discovery_candidate(cand_spoof, orgs)


def test_duplicate_candidates_blocked_in_batch():
    orgs = _orgs()
    c1 = _candidate(source_id="who_doc_one", source_url="https://www.who.int/a.pdf")
    c2 = _candidate(source_id="who_doc_one", source_url="https://www.who.int/b.pdf")
    c3 = _candidate(source_id="who_doc_two", source_url="https://www.who.int/a.pdf")

    valid, blocked = validate_discovery_batch([c1, c2, c3], orgs)
    assert len(valid) == 1
    assert len(blocked) == 2
