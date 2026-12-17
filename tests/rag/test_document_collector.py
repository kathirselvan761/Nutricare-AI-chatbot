"""Automated integration tests for NutriCare AI medical document collector."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from chatbot.rag.collection_config import CollectionConfig
from chatbot.rag.collection_schemas import (
    CandidateMedicalDocument,
    LicenseVerificationEvidence,
    MedicalDocumentDiscoveryResult,
    UsagePermissionAssessment,
)
from chatbot.rag.document_collector import (
    DocumentCollectionError,
    MedicalDocumentCollector,
)
from chatbot.rag.secure_downloader import SecureDownloader
from chatbot.rag.source_config import (
    APPROVED_ORGANIZATIONS_PATH,
    MEDICAL_SOURCE_POLICY_PATH,
    MEDICAL_SOURCE_REGISTRY_PATH,
    SourceRegistryConfig,
)
from chatbot.rag.source_registry import MedicalSourceRegistry


def _setup_env(
    tmp_path: Path,
    *,
    verify_cdc: bool = True,
    max_downloads: int = 25,
) -> tuple[SourceRegistryConfig, CollectionConfig]:
    kb = tmp_path / "medical"
    src = kb / "sources"
    raw = kb / "raw"
    meta = kb / "metadata"
    src.mkdir(parents=True, exist_ok=True)
    raw.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)

    org_data = json.loads(APPROVED_ORGANIZATIONS_PATH.read_text(encoding="utf-8"))
    for org in org_data["organizations"]:
        if org["organization_id"] == "cdc":
            if verify_cdc:
                org["organization_status"] = "ACTIVE"
                org["verification_status"] = "VERIFIED"
                org["verification_date"] = "2026-12-17"
                org["verification_notes"] = "Synthetic test verification."
            else:
                org["organization_status"] = "CANDIDATE"
                org["verification_status"] = "PENDING"
                org["verification_date"] = None
                org["verification_notes"] = "Candidate pending verification."

    doc_data = json.loads(MEDICAL_SOURCE_REGISTRY_PATH.read_text(encoding="utf-8"))
    doc_data["documents"] = []
    policy_data = json.loads(MEDICAL_SOURCE_POLICY_PATH.read_text(encoding="utf-8"))

    org_path = src / "approved_organizations.json"
    doc_path = src / "medical_source_registry.json"
    pol_path = src / "medical_source_policy.json"

    org_path.write_text(json.dumps(org_data, indent=2), encoding="utf-8")
    doc_path.write_text(json.dumps(doc_data, indent=2), encoding="utf-8")
    pol_path.write_text(json.dumps(policy_data, indent=2), encoding="utf-8")

    reg_cfg = SourceRegistryConfig(
        base_dir=tmp_path,
        medical_kb_dir=kb,
        source_registry_dir=src,
        organizations_path=org_path,
        document_registry_path=doc_path,
        policy_path=pol_path,
    )
    col_cfg = CollectionConfig(
        base_dir=tmp_path,
        medical_kb_dir=kb,
        raw_dir=raw,
        metadata_dir=meta,
        temp_dir=raw / ".tmp",
        source_registry_dir=src,
        org_evidence_path=src / "organization_verification_evidence.json",
        discovery_manifest_path=src / "document_discovery_manifest.json",
        collection_manifest_path=src / "collection_manifest.json",
        clinical_review_queue_path=src / "clinical_review_queue.json",
        blocked_sources_path=src / "blocked_sources.json",
        max_document_downloads=max_downloads,
        min_request_delay_seconds=0.0,
    )
    return reg_cfg, col_cfg


def _candidate(
    source_id: str = "cdc_diabetes_01",
    org_id: str = "cdc",
    url: str = "https://www.cdc.gov/diabetes/guide.html",
    license_status: str = "PUBLIC_DOMAIN_VERIFIED",
    download_status: str = "VERIFIED_ALLOWED",
    rag_status: str = "VERIFIED_ALLOWED",
    local_dl: bool = True,
    local_store: bool = True,
) -> CandidateMedicalDocument:
    disc = MedicalDocumentDiscoveryResult(
        source_id=source_id,
        organization_id=org_id,
        document_title=f"Title for {source_id}",
        document_type="html",
        source_url=url,
        official_document_url=url,
        publication_date=date(2025, 1, 15),
        language="en",
        medical_domains=["diabetes"],
        target_audience="general_public_education",
        geographic_scope="United States",
        license_reference="U.S. Government Public Domain" if license_status != "UNKNOWN" else None,
        license_status=license_status,
        usage_permission_status=download_status,
        discovery_date=date(2026, 12, 17),
        relevance_notes="Synthetic collection test candidate.",
    )
    lic = LicenseVerificationEvidence(
        source_id=source_id,
        license_status=license_status,
        license_reference="U.S. Government Public Domain" if license_status != "UNKNOWN" else None,
        license_evidence_url="https://www.cdc.gov/other/agencymaterials.html" if license_status != "UNKNOWN" else None,
        verified_date=date(2026, 12, 17) if license_status != "UNKNOWN" else None,
        attribution_text="Source: CDC",
    )
    perm = UsagePermissionAssessment(
        source_id=source_id,
        public_reading_permitted=True,
        local_download_permitted=local_dl,
        local_storage_permitted=local_store,
        text_extraction_permitted=rag_status == "VERIFIED_ALLOWED",
        indexing_embedding_permitted=rag_status == "VERIFIED_ALLOWED",
        rag_processing_permitted=rag_status == "VERIFIED_ALLOWED",
        download_permission_status=download_status,
        rag_permission_status=rag_status,
        attribution_required=True,
        attribution_text="Source: CDC",
    )
    return CandidateMedicalDocument(
        discovery=disc,
        license_evidence=lic,
        usage_permission=perm,
        source_authenticity_verified=True,
    )


def _mock_downloader(col_cfg: CollectionConfig, body_map: dict[str, bytes]) -> SecureDownloader:
    def handler(request):
        data = body_map[str(request.url)]
        return httpx.Response(
            200,
            headers={"Content-Type": "text/html; charset=utf-8"},
            content=data,
        )

    return SecureDownloader(
        col_cfg,
        transport_factory=lambda domains, on_ip: (
            on_ip("93.184.216.34") or httpx.MockTransport(handler)
        ),
        sleep_fn=lambda _: None,
    )


def test_successful_synthetic_collection_remains_pending_and_idempotent(tmp_path):
    reg_cfg, col_cfg = _setup_env(tmp_path, verify_cdc=True)
    html_body = b"<!DOCTYPE html><html><body><h1>CDC Diabetes</h1><p>Content.</p></body></html>"
    cand = _candidate()
    dl = _mock_downloader(col_cfg, {cand.discovery.source_url: html_body})
    collector = MedicalDocumentCollector(
        registry_config=reg_cfg,
        collection_config=col_cfg,
        downloader=dl,
    )

    manifest = collector.collect([cand], live_network_enabled=True)
    assert manifest.summary.downloaded_documents == 1
    assert manifest.summary.registered_documents == 1
    assert manifest.summary.eligible_documents == 0
    assert manifest.summary.pending_clinical_reviews == 1
    assert manifest.summary.approved_clinical_reviews == 0
    assert manifest.summary.clinical_use_allowed is False
    assert manifest.summary.patient_facing_allowed is False
    assert (col_cfg.raw_dir / "cdc_diabetes_01.html").is_file()
    assert (col_cfg.metadata_dir / "cdc_diabetes_01.json").is_file()

    # Registry loads cleanly and enforces zero eligible docs
    reloaded = MedicalSourceRegistry.load(reg_cfg)
    doc = reloaded.get_document("cdc_diabetes_01")
    assert doc.clinical_review_status == "PENDING"
    assert doc.ingestion_allowed is False
    assert doc.patient_facing_allowed is False
    assert reloaded.list_eligible_documents() == ()

    # Idempotent re-run does not re-download or duplicate
    manifest2 = collector.collect([cand], live_network_enabled=True)
    assert manifest2.summary.downloaded_documents == 0
    assert manifest2.summary.registered_documents == 1


def test_unverified_org_and_unknown_license_blocked(tmp_path):
    reg_cfg, col_cfg = _setup_env(tmp_path, verify_cdc=False)
    cand_unverified_org = _candidate()
    cand_unknown_lic = _candidate(
        source_id="cdc_unknown_lic",
        url="https://www.cdc.gov/diabetes/unknown.html",
        license_status="UNKNOWN",
        download_status="PENDING",
        rag_status="PENDING",
        local_dl=False,
        local_store=False,
    )
    collector = MedicalDocumentCollector(
        registry_config=reg_cfg,
        collection_config=col_cfg,
        downloader=_mock_downloader(col_cfg, {}),
    )

    manifest = collector.collect(
        [cand_unverified_org],
        live_network_enabled=True,
    )
    assert manifest.summary.downloaded_documents == 0
    assert manifest.summary.blocked_documents == 1
    assert manifest.summary.registered_documents == 0
    assert manifest.summary.eligible_documents == 0

    # Verify unknown license is also blocked even when organization IS verified.
    reg_cfg2, col_cfg2 = _setup_env(tmp_path / "verified_org_case", verify_cdc=True)
    collector2 = MedicalDocumentCollector(
        registry_config=reg_cfg2,
        collection_config=col_cfg2,
        downloader=_mock_downloader(col_cfg2, {}),
    )
    manifest2 = collector2.collect(
        [cand_unknown_lic],
        live_network_enabled=True,
    )
    assert manifest2.summary.downloaded_documents == 0
    assert manifest2.summary.blocked_documents == 1
    assert manifest2.blocked_documents[0].reason_category == "UNRESOLVED_LICENSE"


def test_collection_limit_enforcement(tmp_path):
    reg_cfg, col_cfg = _setup_env(tmp_path, verify_cdc=True, max_downloads=1)
    c1 = _candidate(source_id="cdc_doc_one", url="https://www.cdc.gov/d1.html")
    c2 = _candidate(source_id="cdc_doc_two", url="https://www.cdc.gov/d2.html")
    dl = _mock_downloader(
        col_cfg,
        {
            c1.discovery.source_url: b"<html><body><p>Doc 1</p></body></html>",
            c2.discovery.source_url: b"<html><body><p>Doc 2</p></body></html>",
        },
    )
    collector = MedicalDocumentCollector(
        registry_config=reg_cfg,
        collection_config=col_cfg,
        downloader=dl,
    )

    manifest = collector.collect([c1, c2], live_network_enabled=True)
    assert manifest.summary.downloaded_documents == 1
    assert manifest.summary.blocked_documents == 1
    assert any(b.reason_category == "LIMIT_REACHED" for b in manifest.blocked_documents)


def test_atomic_registry_update_rollback_on_validation_failure(tmp_path, monkeypatch):
    reg_cfg, col_cfg = _setup_env(tmp_path, verify_cdc=True)
    original_content = reg_cfg.document_registry_path.read_text(encoding="utf-8")

    collector = MedicalDocumentCollector(
        registry_config=reg_cfg,
        collection_config=col_cfg,
    )

    from chatbot.rag.source_registry import SourceRegistryError

    def failing_registry_load(cfg=None, *, reference_date=None):
        raise SourceRegistryError("Simulated schema validation failure")

    monkeypatch.setattr(
        MedicalSourceRegistry,
        "load",
        staticmethod(failing_registry_load),
    )

    with pytest.raises(DocumentCollectionError):
        collector._atomic_update_document_registry([])

    assert reg_cfg.document_registry_path.read_text(encoding="utf-8") == original_content
