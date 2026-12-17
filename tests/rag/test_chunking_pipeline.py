import json
from datetime import datetime, timezone
from pathlib import Path

from chatbot.rag.chunking_config import ChunkingConfig
from chatbot.rag.chunking_pipeline import ChunkingPipeline, write_chunking_audit_reports
from chatbot.rag.extraction_config import ExtractionConfig
from chatbot.rag.extraction_pipeline import ExtractionPipeline
from tests.rag.test_document_extractor import _setup_isolated_kb


def _make_chunking_config(ext_cfg: ExtractionConfig) -> ChunkingConfig:
    return ChunkingConfig(
        medical_kb_dir=ext_cfg.medical_kb_dir,
        raw_dir=ext_cfg.raw_dir,
        metadata_dir=ext_cfg.metadata_dir,
        processed_dir=ext_cfg.processed_dir,
        candidate_review_dir=ext_cfg.candidate_review_dir,
        cleaned_candidate_review_dir=ext_cfg.processed_dir / "cleaned_candidate_review",
        chunks_root_dir=ext_cfg.medical_kb_dir / "chunks",
        chunks_candidate_review_dir=ext_cfg.medical_kb_dir / "chunks" / "candidate_review",
        extraction_metadata_dir=ext_cfg.extraction_metadata_dir,
        chunking_metadata_dir=ext_cfg.metadata_dir / "chunking",
        source_registry_dir=ext_cfg.source_registry_dir,
        extraction_manifest_path=ext_cfg.extraction_manifest_path,
        chunking_manifest_path=ext_cfg.source_registry_dir / "chunking_manifest.json",
    )


def test_chunking_pipeline_idempotent_isolated_and_freshness_gated(tmp_path: Path) -> None:
    reg_cfg, col_cfg, ext_cfg, raw_file = _setup_isolated_kb(tmp_path / "pipe_ok")
    ext_pipe = ExtractionPipeline(
        registry_config=reg_cfg,
        collection_config=col_cfg,
        extraction_config=ext_cfg,
    )
    ext_pipe.run(min_prose_chars=50)
    raw_before = raw_file.read_bytes()
    ext_json_before = (ext_cfg.candidate_review_dir / "who_guide.json").read_bytes()

    chk_cfg = _make_chunking_config(ext_cfg)
    chk_pipe = ChunkingPipeline(
        registry_config=reg_cfg,
        collection_config=col_cfg,
        chunking_config=chk_cfg,
    )
    manifest1, chunks1 = chk_pipe.run(
        reference_utc=datetime(2026, 12, 17, 1, 0, tzinfo=timezone.utc)
    )
    assert manifest1.summary.documents_inspected == 1
    assert manifest1.summary.documents_chunked == 1
    assert manifest1.summary.production_eligible_documents == 0
    assert manifest1.summary.production_eligible_chunks == 0
    assert manifest1.exact_embedding_tokenizer_verified is False
    assert manifest1.summary.clinical_use_allowed is False
    assert manifest1.summary.patient_facing_allowed is False
    assert len(chunks1) >= 1

    # Isolated outputs only
    assert (chk_cfg.cleaned_candidate_review_dir / "who_guide.json").is_file()
    assert (chk_cfg.chunks_candidate_review_dir / "who_guide.json").is_file()
    assert (chk_cfg.chunking_metadata_dir / "who_guide.json").is_file()
    assert not any(chk_cfg.chunks_root_dir.glob("*.json"))
    assert not (chk_cfg.medical_kb_dir / "indexes").exists()

    # Idempotent re-execution produces identical chunk IDs & zero duplicate files
    manifest2, chunks2 = chk_pipe.run(
        reference_utc=datetime(2026, 12, 17, 1, 0, tzinfo=timezone.utc)
    )
    assert [c.chunk_id for c in chunks2] == [c.chunk_id for c in chunks1]
    assert len(list(chk_cfg.chunks_candidate_review_dir.glob("*"))) == 1
    assert raw_file.read_bytes() == raw_before
    assert (ext_cfg.candidate_review_dir / "who_guide.json").read_bytes() == ext_json_before

    qp, cp, sp = write_chunking_audit_reports(manifest2, chunks2, reports_dir=tmp_path / "audit")
    assert qp.is_file() and cp.is_file() and sp.is_file()


def test_chunking_pipeline_excludes_review_required_and_stale_nhs_docs(tmp_path: Path) -> None:
    # 1. Upstream REVIEW_REQUIRED exclusion (missing publication_date -> extraction status REVIEW_REQUIRED)
    reg_cfg, col_cfg, ext_cfg, _ = _setup_isolated_kb(tmp_path / "rev_excl")
    doc_reg_path = reg_cfg.document_registry_path
    reg_json = json.loads(doc_reg_path.read_text(encoding="utf-8"))
    reg_json["documents"][0]["publication_date"] = None
    doc_reg_path.write_text(json.dumps(reg_json), encoding="utf-8")

    ExtractionPipeline(
        registry_config=reg_cfg,
        collection_config=col_cfg,
        extraction_config=ext_cfg,
    ).run(min_prose_chars=50)

    chk_cfg = _make_chunking_config(ext_cfg)
    manifest, chunks = ChunkingPipeline(
        registry_config=reg_cfg,
        collection_config=col_cfg,
        chunking_config=chk_cfg,
    ).run()
    assert manifest.summary.documents_chunked == 0
    assert manifest.summary.documents_requiring_review == 1
    assert manifest.summary.documents_blocked == 1
    assert len(chunks) == 0

    # 2. Stale 7-day refresh window rejection (NHS style)
    reg2, col2, ext2, _ = _setup_isolated_kb(tmp_path / "stale_nhs")
    ExtractionPipeline(
        registry_config=reg2,
        collection_config=col2,
        extraction_config=ext2,
    ).run(min_prose_chars=50)
    cand_ext_path = ext2.candidate_review_dir / "who_guide.json"
    ext_data = json.loads(cand_ext_path.read_text(encoding="utf-8"))
    ext_data["refresh_requirements"] = "NHS OGL v3.0 requires 7-day refresh."
    cand_ext_path.write_text(json.dumps(ext_data), encoding="utf-8")
    # Update extraction_manifest checksum note not required; pipeline computes hash dynamically from file
    chk2 = _make_chunking_config(ext2)
    m_stale, c_stale = ChunkingPipeline(
        registry_config=reg2,
        collection_config=col2,
        chunking_config=chk2,
    ).run(reference_utc=datetime(2027, 1, 10, 0, 0, tzinfo=timezone.utc))
    assert m_stale.summary.documents_blocked == 1
    assert len(c_stale) == 0
