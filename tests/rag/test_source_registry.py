"""Automated tests for NutriCare AI medical source registry loader."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import date
from pathlib import Path

import pytest

from chatbot.rag.source_config import (
    APPROVED_ORGANIZATIONS_PATH,
    MEDICAL_SOURCE_POLICY_PATH,
    MEDICAL_SOURCE_REGISTRY_PATH,
    SourceRegistryConfig,
)
from chatbot.rag.source_registry import (
    MedicalSourceRegistry,
    SourceRegistryError,
)


def _setup_temp_registry(
    tmp_path: Path,
    *,
    org_override: dict | None = None,
    doc_override: dict | None = None,
    policy_override: dict | None = None,
) -> tuple[SourceRegistryConfig, Path, Path, Path, Path]:
    kb_dir = tmp_path / "medical"
    sources_dir = kb_dir / "sources"
    raw_dir = kb_dir / "raw"
    sources_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    org_data = json.loads(
        APPROVED_ORGANIZATIONS_PATH.read_text(encoding="utf-8")
    )
    for org in org_data["organizations"]:
        org["organization_status"] = "CANDIDATE"
        org["verification_status"] = "PENDING"
        org["verification_date"] = None
    doc_data = json.loads(
        MEDICAL_SOURCE_REGISTRY_PATH.read_text(encoding="utf-8")
    )
    doc_data["documents"] = []
    policy_data = json.loads(
        MEDICAL_SOURCE_POLICY_PATH.read_text(encoding="utf-8")
    )

    if org_override is not None:
        org_data.update(org_override)
    if doc_override is not None:
        doc_data.update(doc_override)
    if policy_override is not None:
        policy_data.update(policy_override)

    org_path = sources_dir / "approved_organizations.json"
    doc_path = sources_dir / "medical_source_registry.json"
    policy_path = sources_dir / "medical_source_policy.json"

    org_path.write_text(json.dumps(org_data, indent=2), encoding="utf-8")
    doc_path.write_text(json.dumps(doc_data, indent=2), encoding="utf-8")
    policy_path.write_text(json.dumps(policy_data, indent=2), encoding="utf-8")

    cfg = SourceRegistryConfig(
        base_dir=tmp_path,
        medical_kb_dir=kb_dir,
        source_registry_dir=sources_dir,
        organizations_path=org_path,
        document_registry_path=doc_path,
        policy_path=policy_path,
    )
    return cfg, org_path, doc_path, policy_path, kb_dir


def _sample_pending_doc(
    source_id: str = "who_pending_doc",
    organization_id: str = "who",
    language: str = "en",
    domains: list[str] | None = None,
    status: str = "CANDIDATE",
) -> dict:
    return {
        "source_id": source_id,
        "organization_id": organization_id,
        "document_title": f"Synthetic {source_id}",
        "document_type": "pdf",
        "source_url": "https://www.who.int/docs/sample.pdf",
        "official_document_url": "https://www.who.int/docs/sample",
        "publication_date": None,
        "last_updated_date": None,
        "document_version": None,
        "language": language,
        "medical_domains": domains or ["diabetes"],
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
        "document_status": status,
        "ingestion_allowed": False,
        "patient_facing_allowed": False,
        "limitations": ["Synthetic test record."],
        "notes": "Test fixture.",
    }


def test_load_empty_registry_and_production_zero_eligible(tmp_path):
    # Verify initial empty registry invariants on an isolated STEP 12.4 snapshot.
    cfg, org_path, *_ = _setup_temp_registry(tmp_path)
    org_data = json.loads(org_path.read_text(encoding="utf-8"))
    for org in org_data["organizations"]:
        org["organization_status"] = "CANDIDATE"
        org["verification_status"] = "PENDING"
        org["verification_date"] = None
    org_path.write_text(json.dumps(org_data, indent=2), encoding="utf-8")

    empty_registry = MedicalSourceRegistry.load(cfg)
    empty_summary = empty_registry.get_summary()
    assert len(empty_registry.list_organizations()) == 11
    assert empty_registry.list_documents() == ()
    assert empty_registry.list_eligible_documents() == ()
    assert empty_summary.verified_organizations == 0
    assert empty_summary.pending_organizations == 11
    assert empty_summary.total_documents == 0
    assert empty_summary.eligible_documents == 0

    # Production registry must always stay fail-closed with zero eligible docs.
    prod_registry = MedicalSourceRegistry.load()
    prod_summary = prod_registry.get_summary()
    assert prod_summary.total_organizations == 11
    assert prod_registry.list_eligible_documents() == ()
    assert prod_summary.eligible_documents == 0
    assert prod_summary.available_domains_with_eligible_docs == ()
    assert prod_summary.fail_closed is True
    assert prod_summary.clinical_use_allowed is False
    assert prod_summary.patient_facing_allowed is False


def test_organization_lookup_production():
    registry = MedicalSourceRegistry.load()
    who = registry.get_organization("who")
    assert who.organization_name == "World Health Organization"
    assert who.verification_status in ("PENDING", "VERIFIED")
    if who.verification_status == "PENDING":
        assert who.verification_date is None
    else:
        assert who.verification_date is not None

    icmr = registry.get_organization("icmr")
    assert "icmr.gov.in" in icmr.allowed_domains

    with pytest.raises(SourceRegistryError):
        registry.get_organization("nonexistent_org")


def test_document_lookup_and_filtering_with_synthetic_temp_registry(tmp_path):
    doc1 = _sample_pending_doc("who_en_diabetes", "who", "en", ["diabetes"])
    doc2 = _sample_pending_doc("who_ta_nutrition", "who", "ta", ["general_nutrition"], status="PENDING")
    doc3 = _sample_pending_doc("who_rejected_doc", "who", "en", ["obesity"], status="REJECTED")

    cfg, *_ = _setup_temp_registry(
        tmp_path,
        doc_override={"documents": [doc1, doc2, doc3]},
    )
    registry = MedicalSourceRegistry.load(cfg)

    assert len(registry.list_documents()) == 3
    assert registry.get_document("who_en_diabetes").language == "en"
    assert len(registry.filter_documents_by_domain("diabetes")) == 1
    assert len(registry.filter_documents_by_language("ta")) == 1
    assert len(registry.filter_documents_by_organization("who")) == 3
    assert len(registry.list_pending_documents()) == 2
    assert len(registry.list_rejected_documents()) == 1
    assert registry.list_eligible_documents() == ()

    missing = registry.get_missing_requirements("who_en_diabetes")
    assert len(missing) > 0
    assert registry.get_document_eligibility("who_en_diabetes").eligible is False

    with pytest.raises(SourceRegistryError):
        registry.get_document("missing_doc")
    with pytest.raises(SourceRegistryError):
        registry.filter_documents_by_language("tanglish")
    with pytest.raises(SourceRegistryError):
        registry.filter_documents_by_domain("unknown_domain")


def test_duplicate_organization_and_document_ids_rejected(tmp_path):
    org_data = json.loads(
        APPROVED_ORGANIZATIONS_PATH.read_text(encoding="utf-8")
    )
    dup_orgs = org_data["organizations"] + [copy.deepcopy(org_data["organizations"][0])]
    cfg, *_ = _setup_temp_registry(
        tmp_path / "dup_org",
        org_override={"organizations": dup_orgs},
    )
    with pytest.raises(SourceRegistryError, match="Duplicate organization_id"):
        MedicalSourceRegistry.load(cfg)

    doc1 = _sample_pending_doc("dup_doc_id")
    doc2 = _sample_pending_doc("dup_doc_id")
    cfg2, *_ = _setup_temp_registry(
        tmp_path / "dup_doc",
        doc_override={"documents": [doc1, doc2]},
    )
    with pytest.raises(SourceRegistryError, match="Duplicate source_id"):
        MedicalSourceRegistry.load(cfg2)


def test_duplicate_file_hash_rejected(tmp_path):
    digest = hashlib.sha256(b"same-content").hexdigest()
    doc1 = _sample_pending_doc("doc_one")
    doc2 = _sample_pending_doc("doc_two")
    doc1["file_sha256"] = digest
    doc2["file_sha256"] = digest

    cfg, *_ = _setup_temp_registry(
        tmp_path,
        doc_override={"documents": [doc1, doc2]},
    )
    with pytest.raises(SourceRegistryError, match="Duplicate file_sha256"):
        MedicalSourceRegistry.load(cfg)


def test_duplicate_json_keys_rejected(tmp_path):
    cfg, _, doc_path, _, _ = _setup_temp_registry(tmp_path)
    doc_path.write_text(
        '{"schema_version": "1.0.0", "schema_version": "1.0.0", "documents": []}',
        encoding="utf-8",
    )
    with pytest.raises(SourceRegistryError, match="Duplicate JSON key"):
        MedicalSourceRegistry.load(cfg)


def test_missing_and_corrupted_files_fail_safely(tmp_path):
    cfg, org_path, doc_path, policy_path, _ = _setup_temp_registry(tmp_path)

    doc_path.write_text("{corrupted json", encoding="utf-8")
    with pytest.raises(SourceRegistryError, match="Failed to parse"):
        MedicalSourceRegistry.load(cfg)

    doc_path.unlink()
    with pytest.raises(SourceRegistryError, match="does not exist"):
        MedicalSourceRegistry.load(cfg)


def test_unsupported_or_mismatched_schema_version_rejected(tmp_path):
    cfg, *_ = _setup_temp_registry(
        tmp_path,
        doc_override={"schema_version": "9.9.9"},
    )
    with pytest.raises(SourceRegistryError, match="schema_version"):
        MedicalSourceRegistry.load(cfg)


def test_unknown_organization_reference_rejected(tmp_path):
    doc = _sample_pending_doc("orphan_doc", organization_id="unknown_org")
    cfg, *_ = _setup_temp_registry(
        tmp_path,
        doc_override={"documents": [doc]},
    )
    with pytest.raises(SourceRegistryError, match="unknown organization"):
        MedicalSourceRegistry.load(cfg)


def test_tampered_root_governance_flags_rejected(tmp_path):
    cfg, *_ = _setup_temp_registry(
        tmp_path,
        org_override={"automatic_document_approval": True},
    )
    with pytest.raises(SourceRegistryError, match="automatic_document_approval"):
        MedicalSourceRegistry.load(cfg)


def test_registry_returns_immutable_collections(tmp_path):
    doc = _sample_pending_doc("who_immutable_test")
    cfg, *_ = _setup_temp_registry(
        tmp_path,
        doc_override={"documents": [doc]},
    )
    registry = MedicalSourceRegistry.load(cfg)
    orgs = registry.list_organizations()
    docs = registry.list_documents()
    summary = registry.get_summary()

    assert isinstance(orgs, tuple)
    assert isinstance(docs, tuple)
    assert not hasattr(orgs, "append")
    assert not hasattr(docs, "append")
    with pytest.raises(Exception):
        summary.eligible_documents = 1  # type: ignore[misc]
    assert registry.get_summary().eligible_documents == 0
