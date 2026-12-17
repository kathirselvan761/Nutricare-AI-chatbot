"""Automated tests for NutriCare AI official organization verifier."""

from __future__ import annotations

import json
from datetime import date

import pytest

from chatbot.rag.collection_schemas import OrganizationVerificationEvidence
from chatbot.rag.organization_verifier import (
    OrganizationVerificationError,
    save_organization_verification_results,
    verify_organization_with_evidence,
)
from chatbot.rag.source_schemas import MedicalSourceOrganization


def _candidate_org() -> MedicalSourceOrganization:
    return MedicalSourceOrganization(
        organization_id="who",
        organization_name="World Health Organization",
        official_website="https://www.who.int",
        allowed_domains=["who.int", "www.who.int"],
        country_or_region="Global",
        organization_type="international_health_agency",
        supported_medical_domains=["general_nutrition", "diabetes"],
        organization_status="CANDIDATE",
        verification_status="PENDING",
        verification_date=None,
        verification_notes="Candidate only.",
    )


def test_verified_official_evidence_marks_org_active_and_verified():
    org = _candidate_org()
    ev = OrganizationVerificationEvidence(
        organization_id="who",
        organization_name="World Health Organization",
        official_website="https://www.who.int",
        official_hostname="who.int",
        verified_subdomains=["www.who.int"],
        organization_type="international_health_agency",
        geographic_scope="Global",
        medical_knowledge_relevance="Global dietary guidelines.",
        publisher_identity_verified=True,
        evidence_urls=["https://www.who.int/about/who-we-are"],
        verification_status="VERIFIED",
        verification_date=date(2026, 12, 17),
    )
    updated_org, _ = verify_organization_with_evidence(org, ev)
    assert updated_org.organization_status == "ACTIVE"
    assert updated_org.verification_status == "VERIFIED"
    assert updated_org.verification_date == date(2026, 12, 17)


def test_missing_or_pending_evidence_keeps_org_pending():
    org = _candidate_org()
    ev = OrganizationVerificationEvidence(
        organization_id="who",
        organization_name="World Health Organization",
        official_website="https://www.who.int",
        official_hostname="who.int",
        verified_subdomains=["www.who.int"],
        organization_type="international_health_agency",
        geographic_scope="Global",
        medical_knowledge_relevance="Global dietary guidelines.",
        publisher_identity_verified=False,
        evidence_urls=[],
        verification_status="PENDING",
        verification_date=None,
    )
    updated_org, _ = verify_organization_with_evidence(org, ev)
    assert updated_org.organization_status == "CANDIDATE"
    assert updated_org.verification_status == "PENDING"
    assert updated_org.verification_date is None


def test_invalid_or_spoofed_evidence_domain_rejected():
    org = _candidate_org()
    bad_ev = OrganizationVerificationEvidence(
        organization_id="who",
        organization_name="World Health Organization",
        official_website="https://www.who.int",
        official_hostname="who.int",
        verified_subdomains=["www.who.int"],
        organization_type="international_health_agency",
        geographic_scope="Global",
        medical_knowledge_relevance="Global dietary guidelines.",
        publisher_identity_verified=True,
        evidence_urls=["https://who.int.attacker.example/about"],
        verification_status="VERIFIED",
        verification_date=date(2026, 12, 17),
    )
    with pytest.raises(OrganizationVerificationError):
        verify_organization_with_evidence(org, bad_ev)

    unapproved_sub_ev = OrganizationVerificationEvidence(
        organization_id="who",
        organization_name="World Health Organization",
        official_website="https://www.who.int",
        official_hostname="who.int",
        verified_subdomains=["www.who.int", "unapproved.who.int"],
        organization_type="international_health_agency",
        geographic_scope="Global",
        medical_knowledge_relevance="Global dietary guidelines.",
        publisher_identity_verified=True,
        evidence_urls=["https://www.who.int/about"],
        verification_status="VERIFIED",
        verification_date=date(2026, 12, 17),
    )
    with pytest.raises(OrganizationVerificationError):
        verify_organization_with_evidence(org, unapproved_sub_ev)


def test_save_organization_verification_preserves_backup_and_flags(tmp_path):
    org = _candidate_org()
    ev = OrganizationVerificationEvidence(
        organization_id="who",
        organization_name="World Health Organization",
        official_website="https://www.who.int",
        official_hostname="who.int",
        verified_subdomains=["www.who.int"],
        organization_type="international_health_agency",
        geographic_scope="Global",
        medical_knowledge_relevance="Global dietary guidelines.",
        publisher_identity_verified=False,
        evidence_urls=[],
        verification_status="PENDING",
    )
    org_path = tmp_path / "approved_organizations.json"
    org_path.write_text('{"original": true}', encoding="utf-8")
    ev_path = tmp_path / "organization_verification_evidence.json"
    bak_path = tmp_path / "approved_organizations.bak.json"

    save_organization_verification_results(
        [org],
        [ev],
        organizations_path=org_path,
        evidence_path=ev_path,
        backup_path=bak_path,
    )

    assert json.loads(bak_path.read_text(encoding="utf-8")) == {"original": True}
    saved_orgs = json.loads(org_path.read_text(encoding="utf-8"))
    assert saved_orgs["automatic_document_approval"] is False
    assert saved_orgs["ingestion_granted_by_allowlist"] is False
    assert saved_orgs["clinical_use_allowed"] is False
    assert saved_orgs["patient_facing_allowed"] is False
