"""Automated tests for NutriCare AI copyright and usage permission verifier."""

from __future__ import annotations

import json
from datetime import date

import pytest

from chatbot.rag.collection_schemas import (
    CandidateMedicalDocument,
    LicenseVerificationEvidence,
    MedicalDocumentDiscoveryResult,
    UsagePermissionAssessment,
)
from chatbot.rag.license_verifier import (
    assess_license_and_permissions,
    evaluate_download_eligibility,
)
from chatbot.rag.source_config import MEDICAL_SOURCE_POLICY_PATH
from chatbot.rag.source_schemas import (
    MedicalSourceOrganization,
    MedicalSourcePolicy,
)


def _policy() -> MedicalSourcePolicy:
    return MedicalSourcePolicy(
        **json.loads(MEDICAL_SOURCE_POLICY_PATH.read_text(encoding="utf-8"))
    )


def _org(*, verified: bool = True) -> MedicalSourceOrganization:
    return MedicalSourceOrganization(
        organization_id="cdc",
        organization_name="Centers for Disease Control and Prevention",
        official_website="https://www.cdc.gov",
        allowed_domains=["cdc.gov", "www.cdc.gov"],
        country_or_region="United States",
        organization_type="government_ministry",
        supported_medical_domains=["diabetes", "general_nutrition"],
        organization_status="ACTIVE" if verified else "CANDIDATE",
        verification_status="VERIFIED" if verified else "PENDING",
        verification_date=date(2026, 12, 17) if verified else None,
    )


def _candidate(
    *,
    license_status: str = "PUBLIC_DOMAIN_VERIFIED",
    license_ref: str | None = "CDC Public Domain / 17 U.S.C. 105",
    license_url: str | None = "https://www.cdc.gov/other/agencymaterials.html",
    verified_date: date | None = date(2026, 12, 17),
    attribution_text: str | None = "Source: CDC",
    download_status: str = "VERIFIED_ALLOWED",
    rag_status: str = "VERIFIED_ALLOWED",
    local_dl: bool | None = True,
    local_store: bool | None = True,
    extract: bool | None = True,
    index: bool | None = True,
    rag: bool | None = True,
) -> CandidateMedicalDocument:
    disc = MedicalDocumentDiscoveryResult(
        source_id="cdc_diabetes_basics",
        organization_id="cdc",
        document_title="Diabetes Basics",
        document_type="html",
        source_url="https://www.cdc.gov/diabetes/about/index.html",
        official_document_url="https://www.cdc.gov/diabetes/about/index.html",
        publication_date=date(2024, 5, 15),
        language="en",
        medical_domains=["diabetes"],
        target_audience="general_public_education",
        geographic_scope="United States",
        license_reference=license_ref,
        license_status=license_status,
        usage_permission_status=download_status,
        discovery_date=date(2026, 12, 17),
        relevance_notes="Core diabetes education.",
    )
    lic = LicenseVerificationEvidence(
        source_id=disc.source_id,
        license_status=license_status,
        license_reference=license_ref,
        license_evidence_url=license_url,
        verified_date=verified_date,
        attribution_text=attribution_text,
    )
    perm = UsagePermissionAssessment(
        source_id=disc.source_id,
        public_reading_permitted=True,
        local_download_permitted=local_dl,
        local_storage_permitted=local_store,
        text_extraction_permitted=extract,
        indexing_embedding_permitted=index,
        rag_processing_permitted=rag,
        download_permission_status=download_status,
        rag_permission_status=rag_status,
        attribution_required=True,
        attribution_text=attribution_text,
    )
    return CandidateMedicalDocument(
        discovery=disc,
        license_evidence=lic,
        usage_permission=perm,
        source_authenticity_verified=True,
    )


def test_verified_download_and_rag_permissions_allowed():
    cand = _candidate()
    policy = _policy()
    dl_ok, rag_ok, reasons = assess_license_and_permissions(
        cand.license_evidence,
        cand.usage_permission,
        policy,
    )
    assert dl_ok is True
    assert rag_ok is True
    assert reasons == ()

    elig = evaluate_download_eligibility(cand, _org(verified=True), policy)
    assert elig.eligible is True
    assert elig.download_allowed is True


def test_separate_download_and_rag_permissions():
    # Download permitted for review/inspection, while RAG processing stays pending.
    cand = _candidate(
        rag_status="PENDING",
        extract=False,
        index=False,
        rag=False,
    )
    policy = _policy()
    dl_ok, rag_ok, reasons = assess_license_and_permissions(
        cand.license_evidence,
        cand.usage_permission,
        policy,
    )
    assert dl_ok is True
    assert rag_ok is False
    assert any("rag" in r.lower() or "extraction" in r.lower() for r in reasons)

    elig = evaluate_download_eligibility(cand, _org(verified=True), policy)
    assert elig.eligible is True


@pytest.mark.parametrize(
    "bad_license",
    [
        "UNKNOWN",
        "PROPRIETARY_RESTRICTED",
        "ALL_RIGHTS_RESERVED",
        "PERMISSION_REQUIRED",
        "DENIED",
    ],
)
def test_unknown_and_restricted_licenses_block_download(bad_license):
    cand = _candidate(
        license_status=bad_license,
        download_status="PENDING",
        rag_status="PENDING",
        local_dl=False,
        local_store=False,
        extract=False,
        index=False,
        rag=False,
    )
    elig = evaluate_download_eligibility(cand, _org(verified=True), _policy())
    assert elig.eligible is False
    assert elig.download_allowed is False


def test_missing_attribution_and_unverified_org_block_download():
    cand_no_attr = _candidate(
        attribution_text=None,
        download_status="PENDING",
        rag_status="PENDING",
        local_dl=True,
        local_store=True,
    )
    dl_ok, _, reasons = assess_license_and_permissions(
        cand_no_attr.license_evidence,
        cand_no_attr.usage_permission,
        _policy(),
    )
    assert dl_ok is False
    assert any("attribution" in r.lower() for r in reasons)

    cand_ok = _candidate()
    elig_unverified_org = evaluate_download_eligibility(
        cand_ok,
        _org(verified=False),
        _policy(),
    )
    assert elig_unverified_org.eligible is False
    assert elig_unverified_org.download_allowed is False
