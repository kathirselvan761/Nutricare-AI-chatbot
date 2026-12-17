from pathlib import Path
import pytest

from chatbot.rag.collection_config import MAX_DOCUMENT_BYTES
from chatbot.rag.extraction_config import (
    CANDIDATE_REVIEW_DIR,
    EXTRACTION_MANIFEST_PATH,
    EXTRACTION_METADATA_DIR,
    ExtractionConfig,
    ExtractionConfigError,
    MAX_CONTENT_BLOCKS,
    MAX_EXTRACTED_CHARS,
    MAX_INPUT_FILE_BYTES,
    MAX_PDF_PAGES,
    PARSING_TIMEOUT_SECONDS,
    SUPPORTED_EXTRACTION_FORMATS,
    SUPPORTED_EXTRACTION_LANGUAGES,
    generate_extraction_output_filename,
    resolve_candidate_review_path,
    resolve_extraction_metadata_path,
)


def test_default_extraction_paths_and_limits() -> None:
    cfg = ExtractionConfig()
    assert cfg.candidate_review_dir == CANDIDATE_REVIEW_DIR
    assert cfg.extraction_metadata_dir == EXTRACTION_METADATA_DIR
    assert cfg.extraction_manifest_path == EXTRACTION_MANIFEST_PATH
    assert cfg.max_input_file_bytes == MAX_INPUT_FILE_BYTES == MAX_DOCUMENT_BYTES
    assert cfg.max_extracted_chars == MAX_EXTRACTED_CHARS == 2_000_000
    assert cfg.max_pdf_pages == MAX_PDF_PAGES == 500
    assert cfg.max_content_blocks == MAX_CONTENT_BLOCKS == 10_000
    assert cfg.parsing_timeout_seconds == PARSING_TIMEOUT_SECONDS == 60.0
    assert cfg.fail_closed is True
    assert cfg.truncate_on_limit is False
    assert cfg.allow_automatic_approval is False
    assert cfg.patient_facing_allowed is False
    assert cfg.clinical_use_allowed is False
    assert cfg.allow_network_fetches is False
    assert SUPPORTED_EXTRACTION_FORMATS == ("pdf", "html", "txt", "md")
    assert SUPPORTED_EXTRACTION_LANGUAGES == ("en", "ta")


def test_safe_output_filename_generation_and_path_resolution() -> None:
    assert generate_extraction_output_filename("WHO_Healthy_Diet") == "who_healthy_diet.json"
    p = resolve_candidate_review_path("who_healthy_diet")
    assert p.parent == CANDIDATE_REVIEW_DIR.resolve()
    m = resolve_extraction_metadata_path("who_healthy_diet")
    assert m.parent == EXTRACTION_METADATA_DIR.resolve()


@pytest.mark.parametrize("bad_id", ["../evil", "a", "foo/bar", "foo\\bar", "bad file", "bad.json", ""])
def test_unsafe_source_id_for_filename_rejected(bad_id: str) -> None:
    with pytest.raises(ExtractionConfigError):
        generate_extraction_output_filename(bad_id)


def test_candidate_review_must_stay_isolated_from_production_dirs(tmp_path: Path) -> None:
    kb = tmp_path / "medical"
    processed = kb / "processed"
    raw = kb / "raw"
    meta = kb / "metadata"
    sources = kb / "sources"
    for d in (processed, raw, meta, sources):
        d.mkdir(parents=True, exist_ok=True)

    # Putting candidate review directly at processed root or production-like folder fails
    with pytest.raises(ExtractionConfigError):
        ExtractionConfig(
            medical_kb_dir=kb,
            raw_dir=raw,
            metadata_dir=meta,
            processed_dir=processed,
            candidate_review_dir=processed,
            extraction_metadata_dir=meta / "extraction",
            source_registry_dir=sources,
            collection_manifest_path=sources / "collection_manifest.json",
            extraction_manifest_path=sources / "extraction_manifest.json",
        )

    for forbidden in ("chunks", "indexes", "production", "approved"):
        with pytest.raises(ExtractionConfigError):
            ExtractionConfig(
                medical_kb_dir=kb,
                raw_dir=raw,
                metadata_dir=meta,
                processed_dir=processed,
                candidate_review_dir=processed / forbidden,
                extraction_metadata_dir=meta / "extraction",
                source_registry_dir=sources,
                collection_manifest_path=sources / "collection_manifest.json",
                extraction_manifest_path=sources / "extraction_manifest.json",
            )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_input_file_bytes": MAX_DOCUMENT_BYTES + 1},
        {"max_input_file_bytes": True},
        {"max_input_file_bytes": 0},
        {"max_extracted_chars": 10},
        {"max_pdf_pages": 0},
        {"max_pdf_pages": 10_000},
        {"max_content_blocks": 5},
        {"parsing_timeout_seconds": 0},
        {"parsing_timeout_seconds": 999.0},
        {"schema_version": "9.9.9"},
        {"parser_version": "   "},
        {"fail_closed": False},
        {"require_extraction_permission": False},
        {"require_raw_integrity_check": False},
        {"require_clinical_review_preservation": False},
        {"enforce_timeouts": False},
        {"truncate_on_limit": True},
        {"allow_automatic_approval": True},
        {"patient_facing_allowed": True},
        {"clinical_use_allowed": True},
        {"allow_network_fetches": True},
    ],
)
def test_invalid_limits_and_safety_relaxation_rejected(kwargs: dict) -> None:
    with pytest.raises(ExtractionConfigError):
        ExtractionConfig(**kwargs)
