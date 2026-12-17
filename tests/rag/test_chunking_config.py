from pathlib import Path
import pytest

from chatbot.rag.chunking_config import (
    CHUNKING_MANIFEST_PATH,
    CHUNKING_METADATA_DIR,
    CHUNKS_CANDIDATE_REVIEW_DIR,
    CLEANED_CANDIDATE_REVIEW_DIR,
    ChunkingConfig,
    ChunkingConfigError,
    MAX_CHUNKS_PER_DOCUMENT,
    MAX_CHUNK_TOKENS,
    MAX_TOTAL_CHUNKS,
    TARGET_CHUNK_TOKENS,
    TARGET_OVERLAP_TOKENS,
    generate_chunking_output_filename,
    resolve_chunk_output_path,
    resolve_chunking_metadata_path,
    resolve_cleaned_document_path,
)


def test_default_chunking_config_paths_and_limits() -> None:
    cfg = ChunkingConfig()
    assert cfg.cleaned_candidate_review_dir == CLEANED_CANDIDATE_REVIEW_DIR
    assert cfg.chunks_candidate_review_dir == CHUNKS_CANDIDATE_REVIEW_DIR
    assert cfg.chunking_metadata_dir == CHUNKING_METADATA_DIR
    assert cfg.chunking_manifest_path == CHUNKING_MANIFEST_PATH
    assert cfg.target_chunk_tokens == TARGET_CHUNK_TOKENS == 200
    assert cfg.max_chunk_tokens == MAX_CHUNK_TOKENS == 256
    assert cfg.target_overlap_tokens == TARGET_OVERLAP_TOKENS == 30
    assert cfg.max_chunks_per_document == MAX_CHUNKS_PER_DOCUMENT == 2_000
    assert cfg.max_total_chunks == MAX_TOTAL_CHUNKS == 20_000
    assert cfg.fail_closed is True
    assert cfg.require_freshness_check is True
    assert cfg.exclude_review_required_docs is True
    assert cfg.allow_automatic_approval is False
    assert cfg.patient_facing_allowed is False
    assert cfg.clinical_use_allowed is False
    assert cfg.allow_model_downloads is False
    assert cfg.allow_embeddings is False
    assert cfg.allow_index_creation is False


def test_output_filename_and_safe_path_resolution() -> None:
    assert generate_chunking_output_filename("CDC_Healthy_Eating") == "cdc_healthy_eating.json"
    assert resolve_cleaned_document_path("who_healthy_diet").parent == CLEANED_CANDIDATE_REVIEW_DIR.resolve()
    assert resolve_chunk_output_path("who_healthy_diet").parent == CHUNKS_CANDIDATE_REVIEW_DIR.resolve()
    assert resolve_chunking_metadata_path("who_healthy_diet").parent == CHUNKING_METADATA_DIR.resolve()


@pytest.mark.parametrize("bad_id", ["../evil", "a", "foo/bar", "bad\\id", "bad.json", ""])
def test_unsafe_chunk_output_ids_rejected(bad_id: str) -> None:
    with pytest.raises(ChunkingConfigError):
        generate_chunking_output_filename(bad_id)


def test_candidate_review_dirs_isolated_from_production_roots(tmp_path: Path) -> None:
    kb = tmp_path / "medical"
    raw = kb / "raw"
    meta = kb / "metadata"
    proc = kb / "processed"
    cand_rev = proc / "candidate_review"
    chunks = kb / "chunks"
    sources = kb / "sources"
    for d in (raw, meta, proc, cand_rev, chunks, sources):
        d.mkdir(parents=True, exist_ok=True)

    # Putting chunks directly into chunks/ root must fail
    with pytest.raises(ChunkingConfigError):
        ChunkingConfig(
            medical_kb_dir=kb,
            raw_dir=raw,
            metadata_dir=meta,
            processed_dir=proc,
            candidate_review_dir=cand_rev,
            cleaned_candidate_review_dir=proc / "cleaned_candidate_review",
            chunks_root_dir=chunks,
            chunks_candidate_review_dir=chunks,
            extraction_metadata_dir=meta / "extraction",
            chunking_metadata_dir=meta / "chunking",
            source_registry_dir=sources,
            extraction_manifest_path=sources / "extraction_manifest.json",
            chunking_manifest_path=sources / "chunking_manifest.json",
        )

    # Putting cleaned docs into processed/ root or extraction candidate_review must fail
    with pytest.raises(ChunkingConfigError):
        ChunkingConfig(
            medical_kb_dir=kb,
            raw_dir=raw,
            metadata_dir=meta,
            processed_dir=proc,
            candidate_review_dir=cand_rev,
            cleaned_candidate_review_dir=cand_rev,
            chunks_root_dir=chunks,
            chunks_candidate_review_dir=chunks / "candidate_review",
            extraction_metadata_dir=meta / "extraction",
            chunking_metadata_dir=meta / "chunking",
            source_registry_dir=sources,
            extraction_manifest_path=sources / "extraction_manifest.json",
            chunking_manifest_path=sources / "chunking_manifest.json",
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_chunk_tokens_min": 250, "target_chunk_tokens": 200},
        {"target_chunk_tokens_max": 300, "max_chunk_tokens": 256},
        {"target_overlap_tokens": 200, "target_chunk_tokens_min": 180},
        {"target_overlap_tokens": -1},
        {"max_chunk_tokens": True},
        {"max_total_chunks": 100, "max_chunks_per_document": 500},
        {"fail_closed": False},
        {"require_freshness_check": False},
        {"require_cleaning_permission": False},
        {"exclude_review_required_docs": False},
        {"allow_automatic_approval": True},
        {"patient_facing_allowed": True},
        {"clinical_use_allowed": True},
        {"allow_model_downloads": True},
        {"allow_embeddings": True},
        {"allow_index_creation": True},
        {"supported_languages": ("en", "ta", "tanglish")},
    ],
)
def test_invalid_chunking_limits_and_safety_overrides_rejected(kwargs: dict) -> None:
    with pytest.raises(ChunkingConfigError):
        ChunkingConfig(**kwargs)
