"""Automated tests for NutriCare AI medical source validator."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from chatbot.rag import source_config
from chatbot.rag.source_config import (
    APPROVED_ORGANIZATIONS_PATH,
    MEDICAL_SOURCE_POLICY_PATH,
    SourceConfigError,
    resolve_safe_path,
)
from chatbot.rag.source_schemas import (
    MedicalDocumentMetadata,
    MedicalSourceOrganization,
    MedicalSourcePolicy,
)
from chatbot.rag.source_validator import (
    SourceValidationError,
    evaluate_document_eligibility,
    validate_source_url,
)


def _load_policy() -> MedicalSourcePolicy:
    raw = json.loads(MEDICAL_SOURCE_POLICY_PATH.read_text(encoding="utf-8"))
    return MedicalSourcePolicy(**raw)


def _verified_org(**overrides) -> MedicalSourceOrganization:
    data = {
        "organization_id": "who",
        "organization_name": "World Health Organization",
        "official_website": "https://www.who.int",
        "allowed_domains": ["who.int", "www.who.int"],
        "country_or_region": "Global",
        "organization_type": "international_health_agency",
        "supported_medical_domains": ["general_nutrition", "diabetes"],
        "organization_status": "ACTIVE",
        "verification_status": "VERIFIED",
        "verification_date": "2026-01-10",
        "verification_notes": "Synthetic verified org for unit tests.",
    }
    data.update(overrides)
    return MedicalSourceOrganization(**data)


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
        verification_notes="Candidate only; pending verification.",
    )


def _approved_doc_in_tmp(
    tmp_path: Path,
    *,
    content: bytes = b"%PDF-1.4 synthetic medical guideline",
    rel_path: str = "raw/who_diabetes.pdf",
    **overrides,
) -> tuple[MedicalDocumentMetadata, Path]:
    kb_dir = tmp_path / "medical"
    file_path = kb_dir / rel_path
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()

    data = {
        "source_id": "who_diabetes_2026",
        "organization_id": "who",
        "document_title": "Synthetic WHO Diabetes Nutrition Reference",
        "document_type": "pdf",
        "source_url": "https://www.who.int/publications/diabetes.pdf",
        "official_document_url": "https://www.who.int/publications/diabetes",
        "publication_date": "2026-01-05",
        "last_updated_date": "2026-01-05",
        "document_version": "1.0",
        "language": "en",
        "medical_domains": ["diabetes", "general_nutrition"],
        "target_audience": "medical_education_rag",
        "geographic_scope": "Global",
        "local_file_path": rel_path,
        "file_sha256": digest,
        "license_status": "OPEN_ACCESS_VERIFIED",
        "license_reference": "CC-BY-NC-SA-3.0-IGO",
        "usage_permission_verified": True,
        "source_authenticity_verified": True,
        "clinical_review_status": "APPROVED",
        "reviewed_by": "Dr. Synthetic Medical Reviewer",
        "review_date": "2026-02-01",
        "next_review_date": "2027-02-01",
        "document_status": "APPROVED",
        "ingestion_allowed": True,
        "patient_facing_allowed": False,
        "limitations": ["Synthetic unit test fixture."],
        "notes": "Unit test approved fixture.",
    }
    data.update(overrides)
    return MedicalDocumentMetadata(**data), kb_dir


def test_valid_https_urls_accepted():
    allowed = ("who.int", "www.who.int")
    assert (
        validate_source_url(
            "https://who.int/nutrition/guide.pdf",
            allowed_domains=allowed,
        )
        == "https://who.int/nutrition/guide.pdf"
    )
    assert (
        validate_source_url(
            "https://www.who.int/nutrition/guide.pdf",
            allowed_domains=allowed,
        )
        == "https://www.who.int/nutrition/guide.pdf"
    )


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "http://www.who.int/guide.pdf",
        "https://who.int.attacker.example/guide.pdf",
        "https://evilwho.int/guide.pdf",
        "https://unapproved.who.int/guide.pdf",
        "https://user:secret@www.who.int/guide.pdf",
        "https://www.who.int@attacker.example/guide.pdf",
        "https://127.0.0.1/guide.pdf",
        "https://10.0.0.5/guide.pdf",
        "https://192.168.1.10/guide.pdf",
        "https://169.254.169.254/latest/meta-data",
        "https://8.8.8.8/guide.pdf",
        "https://[::1]/guide.pdf",
        "https://2130706433/guide.pdf",
        "https://0x7f000001/guide.pdf",
        "https://localhost/guide.pdf",
        "https://api.localhost/guide.pdf",
        "https://service.local/guide.pdf",
        "https://www.who.int:8080/guide.pdf",
        "https://www.who.int:8443/guide.pdf",
        "file:///C:/Windows/win.ini",
        "javascript:alert(1)",
    ],
)
def test_unsafe_and_spoofed_urls_rejected(unsafe_url):
    with pytest.raises(SourceValidationError):
        validate_source_url(
            unsafe_url,
            allowed_domains=("who.int", "www.who.int"),
        )


def test_path_traversal_and_symlink_junction_escape_rejected(tmp_path, monkeypatch):
    kb_dir = tmp_path / "medical"
    (kb_dir / "raw").mkdir(parents=True)
    outside = tmp_path / "secret.pdf"
    outside.write_bytes(b"secret")

    with pytest.raises(SourceConfigError):
        resolve_safe_path("../secret.pdf", allowed_root=kb_dir)

    with pytest.raises(SourceConfigError):
        resolve_safe_path(str(outside), allowed_root=kb_dir)

    monkeypatch.setattr(
        source_config,
        "_is_junction_or_symlink",
        lambda p: p.name == "escape_link",
    )
    with pytest.raises(SourceConfigError):
        resolve_safe_path("raw/escape_link/secret.pdf", allowed_root=kb_dir)


def test_fully_verified_synthetic_document_is_eligible(tmp_path):
    policy = _load_policy()
    org = _verified_org()
    doc, kb_dir = _approved_doc_in_tmp(tmp_path)

    decision = evaluate_document_eligibility(
        doc,
        org,
        policy,
        allowed_root=kb_dir,
        reference_date=date(2026, 6, 1),
    )
    assert decision.eligible is True
    assert decision.ingestion_allowed is True
    assert decision.patient_facing_allowed is False
    assert decision.clinical_use_allowed is False
    assert decision.reasons == ()


def test_unverified_candidate_org_blocks_even_approved_document(tmp_path):
    policy = _load_policy()
    candidate_org = _candidate_org()
    doc, kb_dir = _approved_doc_in_tmp(tmp_path)

    decision = evaluate_document_eligibility(
        doc,
        candidate_org,
        policy,
        allowed_root=kb_dir,
        reference_date=date(2026, 6, 1),
    )
    assert decision.eligible is False
    assert decision.ingestion_allowed is False
    assert any("not verified/active" in r for r in decision.reasons)


def test_file_integrity_mismatch_and_invalid_hash_fail_closed(tmp_path):
    policy = _load_policy()
    org = _verified_org()
    doc, kb_dir = _approved_doc_in_tmp(tmp_path)

    # Tamper with file content on disk after digest computation.
    (kb_dir / "raw" / "who_diabetes.pdf").write_bytes(b"tampered bytes")

    decision = evaluate_document_eligibility(
        doc,
        org,
        policy,
        allowed_root=kb_dir,
        reference_date=date(2026, 6, 1),
    )
    assert decision.eligible is False
    assert decision.ingestion_allowed is False
    assert any("SHA256" in r for r in decision.reasons)

    # Invalid hash in raw mapping payload is rejected.
    raw_bad = doc.model_dump()
    raw_bad["file_sha256"] = "not_a_sha256"
    bad_decision = evaluate_document_eligibility(
        raw_bad,
        org,
        policy,
        allowed_root=kb_dir,
        reference_date=date(2026, 6, 1),
    )
    assert bad_decision.eligible is False
    assert bad_decision.ingestion_allowed is False


def test_expired_and_too_old_clinical_review_rejected(tmp_path):
    policy = _load_policy()
    org = _verified_org()
    doc, kb_dir = _approved_doc_in_tmp(
        tmp_path,
        review_date="2025-01-01",
        next_review_date="2026-06-01",
    )

    # Exceeds max_review_age_days=365 on 2026-03-01 (424 days old).
    old_decision = evaluate_document_eligibility(
        doc,
        org,
        policy,
        allowed_root=kb_dir,
        reference_date=date(2026, 3, 1),
    )
    assert old_decision.eligible is False
    assert any("exceeds policy maximum" in r for r in old_decision.reasons)

    # Past next_review_date on 2026-07-01.
    expired_decision = evaluate_document_eligibility(
        doc,
        org,
        policy,
        allowed_root=kb_dir,
        reference_date=date(2026, 7, 1),
    )
    assert expired_decision.eligible is False
    assert any("expired" in r.lower() for r in expired_decision.reasons)


@pytest.mark.parametrize(
    "status",
    ["REJECTED", "WITHDRAWN", "SUPERSEDED", "EXPIRED"],
)
def test_non_approved_document_statuses_blocked(tmp_path, status):
    policy = _load_policy()
    org = _verified_org()
    doc, kb_dir = _approved_doc_in_tmp(
        tmp_path,
        document_status=status,
        ingestion_allowed=False,
    )

    decision = evaluate_document_eligibility(
        doc,
        org,
        policy,
        allowed_root=kb_dir,
        reference_date=date(2026, 6, 1),
    )
    assert decision.eligible is False
    assert decision.ingestion_allowed is False


@pytest.mark.parametrize(
    "tamper_updates",
    [
        {"license_status": "UNKNOWN", "usage_permission_verified": False},
        {"source_authenticity_verified": False},
        {"clinical_review_status": "PENDING", "reviewed_by": None},
        {"reviewed_by": "gemini"},
        {"patient_facing_allowed": True},
    ],
)
def test_unsafe_approval_flag_overrides_fail_closed(tmp_path, tamper_updates):
    policy = _load_policy()
    org = _verified_org()
    doc, kb_dir = _approved_doc_in_tmp(tmp_path)

    raw = doc.model_dump()
    raw.update(tamper_updates)
    raw["ingestion_allowed"] = True  # Attempt unsafe override

    decision = evaluate_document_eligibility(
        raw,
        org,
        policy,
        allowed_root=kb_dir,
        reference_date=date(2026, 6, 1),
    )
    assert decision.eligible is False
    assert decision.ingestion_allowed is False
    assert decision.patient_facing_allowed is False
    assert decision.clinical_use_allowed is False


def test_unapproved_subdomain_on_document_url_blocks_eligibility(tmp_path):
    policy = _load_policy()
    org = _verified_org()
    doc, kb_dir = _approved_doc_in_tmp(
        tmp_path,
        source_url="https://blog.who.int/unofficial.pdf",
    )

    decision = evaluate_document_eligibility(
        doc,
        org,
        policy,
        allowed_root=kb_dir,
        reference_date=date(2026, 6, 1),
    )
    assert decision.eligible is False
    assert decision.ingestion_allowed is False
    assert any("allowed official domains" in r for r in decision.reasons)
