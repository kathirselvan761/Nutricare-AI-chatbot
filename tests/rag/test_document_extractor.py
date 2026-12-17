import hashlib
import json
import sys
from pathlib import Path
import pymupdf
import pytest

from chatbot.rag.collection_config import CollectionConfig
from chatbot.rag.document_extractor import (
    DocumentExtractionBlockedError,
    DocumentExtractionFailedError,
    MedicalDocumentExtractor,
    ParserTimeoutError,
    run_bounded_subprocess_command,
)
from chatbot.rag.extraction_config import ExtractionConfig
from chatbot.rag.source_config import MEDICAL_SOURCE_POLICY_PATH, SourceRegistryConfig


def _setup_isolated_kb(
    tmp_path: Path,
    *,
    filename: str = "who_guide.html",
    raw_bytes: bytes | None = None,
    doc_type: str = "html",
    source_id: str = "who_guide",
    org_verified: bool = True,
    license_status: str = "CREATIVE_COMMONS_VERIFIED",
    text_extraction_permitted: bool = True,
    blocked_in_manifest: bool = False,
) -> tuple[SourceRegistryConfig, CollectionConfig, ExtractionConfig, Path]:
    kb = tmp_path / "medical"
    raw = kb / "raw"
    tmp = raw / ".tmp"
    meta = kb / "metadata"
    ext_meta = meta / "extraction"
    proc = kb / "processed"
    cand_rev = proc / "candidate_review"
    sources = kb / "sources"
    for d in (raw, tmp, meta, ext_meta, proc, cand_rev, sources):
        d.mkdir(parents=True, exist_ok=True)

    policy_data = json.loads(MEDICAL_SOURCE_POLICY_PATH.read_text(encoding="utf-8"))
    (sources / "medical_source_policy.json").write_text(json.dumps(policy_data), encoding="utf-8")

    org_data = {
        "schema_version": "1.0.0",
        "automatic_document_approval": False,
        "ingestion_granted_by_allowlist": False,
        "clinical_use_allowed": False,
        "patient_facing_allowed": False,
        "organizations": [
            {
                "organization_id": "who",
                "organization_name": "World Health Organization",
                "official_website": "https://www.who.int/",
                "allowed_domains": ["www.who.int", "who.int"],
                "country_or_region": "Global",
                "organization_type": "international_health_agency",
                "supported_medical_domains": ["general_nutrition", "diabetes"],
                "organization_status": "ACTIVE" if org_verified else "CANDIDATE",
                "verification_status": "VERIFIED" if org_verified else "PENDING",
                "verification_date": "2026-12-17" if org_verified else None,
                "verification_notes": "Synthetic fixture",
            }
        ],
    }
    (sources / "approved_organizations.json").write_text(json.dumps(org_data), encoding="utf-8")

    target_file = raw / filename
    if raw_bytes is None:
        raw_bytes = (
            b"<!doctype html><html><head><title>Healthy Diet</title></head><body>"
            b"<section id='content'><h1>Healthy Diet</h1><article class='sf-detail-body-wrapper'>"
            b"<h2>Guidance</h2><p>Limit free sugars to less than 10% of total energy intake and salt "
            b"below 5 g per day to reduce hypertension and cardiovascular risks across populations.</p>"
            b"</article></section></body></html>"
        )
    target_file.write_bytes(raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()

    doc_data = {
        "schema_version": "1.0.0",
        "registry_purpose": "Isolated extraction test registry",
        "default_ingestion_restrictions": {
            "fail_closed": True,
            "automatic_approval_allowed": False,
            "patient_facing_allowed": False,
            "clinical_use_allowed": False,
            "initial_eligible_document_count": 0,
        },
        "documents": [
            {
                "source_id": source_id,
                "organization_id": "who",
                "document_title": "Healthy Diet",
                "document_type": doc_type,
                "source_url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
                "official_document_url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
                "publication_date": "2026-01-26",
                "last_updated_date": "2026-01-26",
                "document_version": "1.0",
                "language": "en",
                "medical_domains": ["general_nutrition"],
                "target_audience": "general_public",
                "geographic_scope": "Global",
                "local_file_path": f"raw/{filename}",
                "file_sha256": sha,
                "license_status": license_status,
                "license_reference": "CC BY-NC-SA 3.0 IGO" if license_status == "CREATIVE_COMMONS_VERIFIED" else None,
                "usage_permission_verified": license_status == "CREATIVE_COMMONS_VERIFIED",
                "source_authenticity_verified": True,
                "clinical_review_status": "PENDING",
                "document_status": "PENDING",
                "ingestion_allowed": False,
                "patient_facing_allowed": False,
                "limitations": ["Non-commercial use only."],
            }
        ],
    }
    (sources / "medical_source_registry.json").write_text(json.dumps(doc_data), encoding="utf-8")

    # Candidate metadata
    (meta / f"{source_id}.json").write_text(
        json.dumps({
            "schema_version": "1.0.0",
            "source_id": source_id,
            "discovery": {
                "source_id": source_id,
                "organization_id": "who",
                "document_title": "Healthy Diet",
                "document_type": doc_type,
                "source_url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
                "official_document_url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
                "publication_date": "2026-01-26",
                "last_updated_date": "2026-01-26",
                "document_version": "1.0",
                "language": "en",
                "medical_domains": ["general_nutrition"],
                "target_audience": "general_public",
                "geographic_scope": "Global",
                "license_reference": "CC BY-NC-SA 3.0 IGO",
                "license_status": license_status,
                "usage_permission_status": "VERIFIED_ALLOWED" if text_extraction_permitted else "PENDING",
                "discovery_date": "2026-12-17",
                "relevance_notes": "Synthetic fixture",
            },
            "license_evidence": {
                "source_id": source_id,
                "license_status": license_status,
                "license_reference": "CC BY-NC-SA 3.0 IGO",
                "license_evidence_url": "https://www.who.int/about",
                "verified_date": "2026-12-17",
                "attribution_text": "World Health Organization 2026.",
                "commercial_use_allowed": False,
                "redistribution_allowed": True,
                "restrictions": ["Non-commercial use only."],
            },
            "usage_permission": {
                "source_id": source_id,
                "local_download_permitted": True,
                "local_storage_permitted": True,
                "text_extraction_permitted": text_extraction_permitted,
                "indexing_embedding_permitted": True,
                "rag_processing_permitted": True,
                "download_permission_status": "VERIFIED_ALLOWED",
                "rag_permission_status": "VERIFIED_ALLOWED" if text_extraction_permitted else "PENDING",
                "attribution_required": True,
                "attribution_text": "World Health Organization 2026.",
                "restrictions": ["Non-commercial use only."],
            },
            "download_result": {
                "source_id": source_id,
                "source_url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
                "final_url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
                "status": "DOWNLOADED",
                "http_status": 200,
                "content_type": {"html": "text/html", "pdf": "application/pdf", "md": "text/markdown", "txt": "text/plain"}[doc_type],
                "local_file_path": f"raw/{filename}",
                "file_size_bytes": len(raw_bytes),
                "decompressed_size_bytes": len(raw_bytes),
                "file_sha256": sha,
                "redirect_count": 0,
                "downloaded_at_utc": "2026-12-17T00:00:00+00:00",
            },
        }),
        encoding="utf-8",
    )

    manifest = {
        "schema_version": "1.0.0",
        "generated_at_utc": "2026-12-17T00:00:00+00:00",
        "collection_mode": "OFFLINE_GOVERNED_COLLECTION",
        "live_network_downloads_enabled": False,
        "summary": {
            "total_organizations": 1,
            "verified_organizations": 1 if org_verified else 0,
            "pending_organizations": 0 if org_verified else 1,
            "discovered_documents": 1,
            "downloaded_documents": 0 if blocked_in_manifest else 1,
            "blocked_documents": 1 if blocked_in_manifest else 0,
            "registered_documents": 1,
            "eligible_documents": 0,
            "english_documents": 1,
            "tamil_documents": 0,
            "represented_domains": ["general_nutrition"],
            "domains_with_eligible_docs": [],
            "missing_domains": [],
            "download_permissions_verified": 1,
            "rag_permissions_verified": 1,
            "unknown_licenses": 0,
            "pending_clinical_reviews": 1,
            "approved_clinical_reviews": 0,
            "total_downloaded_bytes": len(raw_bytes),
        },
        "downloaded_documents": [] if blocked_in_manifest else [
            {
                "source_id": source_id,
                "source_url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
                "final_url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
                "status": "DOWNLOADED",
                "http_status": 200,
                "content_type": {"html": "text/html", "pdf": "application/pdf", "md": "text/markdown", "txt": "text/plain"}[doc_type],
                "local_file_path": f"raw/{filename}",
                "file_size_bytes": len(raw_bytes),
                "decompressed_size_bytes": len(raw_bytes),
                "file_sha256": sha,
                "redirect_count": 0,
                "downloaded_at_utc": "2026-12-17T00:00:00+00:00",
            }
        ],
        "blocked_documents": [
            {
                "source_id": source_id,
                "organization_id": "who",
                "document_title": "Healthy Diet",
                "source_url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
                "reason_category": "RESTRICTED_LICENSE",
                "reasons": ["Blocked"],
                "blocked_at_utc": "2026-12-17T00:00:00+00:00",
            }
        ] if blocked_in_manifest else [],
        "clinical_review_queue": [],
    }
    (sources / "collection_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    reg_cfg = SourceRegistryConfig(
        medical_kb_dir=kb,
        source_registry_dir=sources,
        organizations_path=sources / "approved_organizations.json",
        document_registry_path=sources / "medical_source_registry.json",
        policy_path=sources / "medical_source_policy.json",
    )
    col_cfg = CollectionConfig(
        medical_kb_dir=kb,
        raw_dir=raw,
        metadata_dir=meta,
        temp_dir=tmp,
        source_registry_dir=sources,
        org_evidence_path=sources / "organization_verification_evidence.json",
        discovery_manifest_path=sources / "document_discovery_manifest.json",
        collection_manifest_path=sources / "collection_manifest.json",
        clinical_review_queue_path=sources / "clinical_review_queue.json",
        blocked_sources_path=sources / "blocked_sources.json",
    )
    ext_cfg = ExtractionConfig(
        medical_kb_dir=kb,
        raw_dir=raw,
        metadata_dir=meta,
        processed_dir=proc,
        candidate_review_dir=cand_rev,
        extraction_metadata_dir=ext_meta,
        source_registry_dir=sources,
        collection_manifest_path=sources / "collection_manifest.json",
        extraction_manifest_path=sources / "extraction_manifest.json",
    )
    return reg_cfg, col_cfg, ext_cfg, target_file


def test_extractor_processes_permitted_html_pdf_and_markdown(tmp_path: Path) -> None:
    reg_cfg, col_cfg, ext_cfg, _ = _setup_isolated_kb(tmp_path / "html_case")
    extractor = MedicalDocumentExtractor(
        registry_config=reg_cfg,
        collection_config=col_cfg,
        extraction_config=ext_cfg,
    )
    doc, q = extractor.extract_document("who_guide", min_prose_chars=50)
    assert q.quality_status == "PASS"
    assert doc.clinical_review_status == "PENDING"
    assert doc.ingestion_allowed is False
    assert doc.attribution_requirements == "World Health Organization 2026."

    # Synthetic PDF via PyMuPDF
    pdf_path = tmp_path / "tmp_gen.pdf"
    pdoc = pymupdf.open()
    page = pdoc.new_page()
    page.insert_text((72, 72), "Medical PDF Summary\nKeep fasting glucose < 100 mg/dL.", fontsize=11)
    pdoc.set_metadata({"title": "WHO Glucose PDF"})
    pdoc.save(str(pdf_path))
    pdoc.close()
    reg_pdf, col_pdf, ext_pdf, _ = _setup_isolated_kb(
        tmp_path / "pdf_case",
        filename="who_pdf.pdf",
        raw_bytes=pdf_path.read_bytes(),
        doc_type="pdf",
        source_id="who_pdf",
    )
    ext2 = MedicalDocumentExtractor(
        registry_config=reg_pdf,
        collection_config=col_pdf,
        extraction_config=ext_pdf,
    )
    p_out, pq = ext2.extract_document("who_pdf", min_prose_chars=10)
    assert p_out.document_format == "pdf"
    assert p_out.statistics.page_count == 1
    assert pq.ingestion_allowed is False

    # Synthetic Markdown
    reg_md, col_md, ext_md, _ = _setup_isolated_kb(
        tmp_path / "md_case",
        filename="who_notes.md",
        raw_bytes="# Fiber Intake\n\nConsume at least 25 g of dietary fiber daily.\n".encode("utf-8"),
        doc_type="md",
        source_id="who_notes",
    )
    ext3 = MedicalDocumentExtractor(
        registry_config=reg_md,
        collection_config=col_md,
        extraction_config=ext_md,
    )
    m_out, mq = ext3.extract_document("who_notes", min_prose_chars=10)
    assert mq.quality_status == "PASS"
    assert "25 g" in " ".join(b.original_text for b in m_out.content_blocks)


def test_extractor_blocks_unauthorized_unknown_and_corrupted_inputs(tmp_path: Path) -> None:
    # Blocked source in manifest
    r1, c1, e1, _ = _setup_isolated_kb(tmp_path / "blk", blocked_in_manifest=True)
    with pytest.raises(DocumentExtractionBlockedError):
        MedicalDocumentExtractor(registry_config=r1, collection_config=c1, extraction_config=e1).extract_document("who_guide")

    # Missing text extraction permission
    r2, c2, e2, _ = _setup_isolated_kb(tmp_path / "noperm", text_extraction_permitted=False)
    with pytest.raises(DocumentExtractionBlockedError):
        MedicalDocumentExtractor(registry_config=r2, collection_config=c2, extraction_config=e2).extract_document("who_guide")

    # Unverified org
    r3, c3, e3, _ = _setup_isolated_kb(tmp_path / "unver", org_verified=False)
    with pytest.raises(DocumentExtractionBlockedError):
        MedicalDocumentExtractor(registry_config=r3, collection_config=c3, extraction_config=e3).extract_document("who_guide")

    # Unknown source_id
    with pytest.raises(DocumentExtractionBlockedError):
        MedicalDocumentExtractor(registry_config=r2, collection_config=c2, extraction_config=e2).extract_document("nonexistent_id")

    # Extension spoof / SHA tampering
    r4, c4, e4, target_file = _setup_isolated_kb(tmp_path / "tamper")
    target_file.write_bytes(b"%PDF-1.7\n%%EOF")
    with pytest.raises(DocumentExtractionFailedError):
        MedicalDocumentExtractor(registry_config=r4, collection_config=c4, extraction_config=e4).extract_document("who_guide")


def test_bounded_subprocess_timeout_terminates_runaway_worker() -> None:
    with pytest.raises(ParserTimeoutError):
        run_bounded_subprocess_command(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            timeout_seconds=0.3,
        )
