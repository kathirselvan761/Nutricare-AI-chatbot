from datetime import date
import pytest
from pydantic import ValidationError

from chatbot.rag.chunking_schemas import (
    ChunkPermissionMetadata,
    ChunkSourceProvenance,
    CleaningRequest,
    MedicalTextChunk,
    OverlapMetadata,
    TokenEstimationResult,
)


def _sample_chunk_kwargs() -> dict:
    return {
        "chunk_id": "who_diet_chk_0000_a1b2c3d4",
        "source_id": "who_diet",
        "organization_id": "who",
        "document_title": "Healthy Diet",
        "source_url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
        "official_document_url": "https://www.who.int/news-room/fact-sheets/detail/healthy-diet",
        "document_version": "1.0",
        "publication_date": date(2026, 1, 26),
        "last_updated_date": date(2026, 1, 26),
        "language": "en",
        "medical_domains": ("general_nutrition",),
        "target_audience": "general_public",
        "geographic_scope": "Global",
        "section_id": "who_diet_sec_0000_deadbeef",
        "heading_path": ("Healthy Diet", "Salt"),
        "chunk_index": 0,
        "original_block_ids": ("who_diet_blk_0000", "who_diet_blk_0001"),
        "original_source_locations": ("html:h1", "html:p[1]"),
        "chunk_text": "[Healthy Diet > Salt]\nLimit salt intake to < 5 g/day.",
        "character_count": 53,
        "word_count": 11,
        "estimated_token_count": 16,
        "token_count_method": "conservative_unicode_subword_heuristic (nutricare-offline-token-estimator/1.0.0)",
        "overlap_metadata": OverlapMetadata(),
        "warning_context": (),
        "license_status": "CREATIVE_COMMONS_VERIFIED",
        "license_reference": "CC BY-NC-SA 3.0 IGO",
        "attribution_requirements": "WHO 2026",
        "usage_restrictions": ("Non-commercial use only",),
        "refresh_requirements": None,
        "raw_file_sha256": "a" * 64,
        "extracted_document_sha256": "b" * 64,
        "chunk_sha256": "c" * 64,
        "cleaning_version": "nutricare-cleaner/1.0.0",
        "chunking_version": "nutricare-section-chunker/1.0.0",
        "quality_status": "PASS",
        "clinical_review_status": "PENDING",
        "ingestion_allowed": False,
        "patient_facing_allowed": False,
        "clinical_use_allowed": False,
    }


def test_valid_chunk_schema_immutability_and_roundtrip() -> None:
    chunk = MedicalTextChunk(**_sample_chunk_kwargs())
    assert chunk.estimated_token_count == 16
    assert chunk.ingestion_allowed is False
    reloaded = MedicalTextChunk.model_validate_json(chunk.model_dump_json())
    assert reloaded == chunk

    with pytest.raises(ValidationError):
        chunk.chunk_text = "Tampered"  # type: ignore[misc]


@pytest.mark.parametrize(
    "override",
    [
        {"ingestion_allowed": True},
        {"patient_facing_allowed": True},
        {"clinical_use_allowed": True},
        {"clinical_review_status": "APPROVED"},
        {"unexpected_key": "rejected"},
        {"source_id": "../bad"},
        {"chunk_id": "bad"},
        {"raw_file_sha256": "bad"},
        {"chunk_sha256": "123"},
        {"estimated_token_count": 0},
        {"estimated_token_count": "16"},  # strict=True forbids str->int coercion
        {"original_block_ids": ()},
        {"source_url": "http://www.who.int/insecure"},
    ],
)
def test_invalid_chunk_fields_and_unsafe_flags_rejected(override: dict) -> None:
    kw = _sample_chunk_kwargs()
    kw.update(override)
    with pytest.raises(ValidationError):
        MedicalTextChunk(**kw)


def test_permission_gate_and_token_estimation_schema_invariants() -> None:
    with pytest.raises(ValidationError):
        ChunkPermissionMetadata(
            license_status="CREATIVE_COMMONS_VERIFIED",
            license_reference="CC BY-NC-SA 3.0 IGO",
            freshness_status="STALE",
            cleaning_permitted=True,
            chunking_permitted=True,
            candidate_review_storage_permitted=True,
        )

    with pytest.raises(ValidationError):
        TokenEstimationResult(
            text_char_count=10,
            word_count=2,
            non_ascii_char_count=0,
            unicode_script_detected="latin_ascii",
            numeric_symbol_count=0,
            estimated_token_count=3,
            estimation_method="heuristic",
            estimator_version="1.0.0",
            is_exact_model_tokenizer=True,  # type: ignore[arg-type]
            calibration_note="No model downloaded",
        )

    req = CleaningRequest(source_id="who_diet", extracted_document_sha256="d" * 64)
    prov = ChunkSourceProvenance(
        source_id="who_diet",
        organization_id="who",
        document_title="Healthy Diet",
        source_url="https://www.who.int/test",
        official_document_url="https://www.who.int/test",
        language="en",
        medical_domains=("general_nutrition",),
        target_audience="general_public",
        geographic_scope="Global",
        raw_file_sha256="a" * 64,
        extracted_document_sha256="d" * 64,
    )
    assert req.source_id == prov.source_id
