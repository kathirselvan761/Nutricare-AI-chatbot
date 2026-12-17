import json
from pathlib import Path

from chatbot.rag.extraction_pipeline import ExtractionPipeline, write_audit_reports
from tests.rag.test_document_extractor import _setup_isolated_kb


def test_extraction_pipeline_atomic_idempotent_and_isolated(tmp_path: Path) -> None:
    reg_cfg, col_cfg, ext_cfg, raw_file = _setup_isolated_kb(tmp_path / "pipe")
    raw_before = raw_file.read_bytes()
    reg_before = reg_cfg.document_registry_path.read_text(encoding="utf-8")

    pipeline = ExtractionPipeline(
        registry_config=reg_cfg,
        collection_config=col_cfg,
        extraction_config=ext_cfg,
    )
    manifest1, docs1 = pipeline.run(min_prose_chars=50)
    assert manifest1.summary.total_collected_documents == 1
    assert manifest1.summary.successfully_extracted_pass == 1
    assert manifest1.summary.eligible_for_production_ingestion == 0
    assert manifest1.summary.pending_clinical_reviews == 1
    assert manifest1.summary.approved_clinical_reviews == 0
    assert manifest1.summary.clinical_use_allowed is False
    assert manifest1.summary.patient_facing_allowed is False

    cand_file = ext_cfg.candidate_review_dir / "who_guide.json"
    meta_file = ext_cfg.extraction_metadata_dir / "who_guide.json"
    assert cand_file.is_file()
    assert meta_file.is_file()
    assert ext_cfg.extraction_manifest_path.is_file()

    # No stray outputs anywhere in chunks/ or processed root
    assert not any(ext_cfg.processed_dir.glob("*.json"))
    assert not (ext_cfg.medical_kb_dir / "chunks").exists()

    # Idempotent re-execution creates no duplicates or temp remnants
    manifest2, docs2 = pipeline.run(min_prose_chars=50)
    assert len(list(ext_cfg.candidate_review_dir.glob("*"))) == 1
    assert len(list(ext_cfg.extraction_metadata_dir.glob("*"))) == 1
    assert manifest2.summary.successfully_extracted_pass == manifest1.summary.successfully_extracted_pass
    assert len(docs2) == len(docs1) == 1

    # Raw document and source registry untouched
    assert raw_file.read_bytes() == raw_before
    assert reg_cfg.document_registry_path.read_text(encoding="utf-8") == reg_before

    # Audit reports writer works cleanly
    q_path, c_path = write_audit_reports(manifest2, docs2, reports_dir=tmp_path / "reports")
    assert q_path.is_file() and c_path.is_file()
    comp = json.loads(c_path.read_text(encoding="utf-8"))
    assert comp["clinical_review_performed"] is False


def test_extraction_pipeline_handles_tampered_file_and_blocked_source(tmp_path: Path) -> None:
    reg_cfg, col_cfg, ext_cfg, raw_file = _setup_isolated_kb(tmp_path / "pipe_fail")
    # Tamper local raw file after collection manifest recorded original SHA256
    raw_file.write_bytes(b"<!doctype html><html><body><p>tampered</p></body></html>")

    pipeline = ExtractionPipeline(
        registry_config=reg_cfg,
        collection_config=col_cfg,
        extraction_config=ext_cfg,
    )
    manifest, docs = pipeline.run(min_prose_chars=50)
    assert manifest.summary.failed_extractions == 1
    assert len(docs) == 0
    assert not (ext_cfg.candidate_review_dir / "who_guide.json").exists()
