from datetime import date
import pytest
from pydantic import ValidationError

from chatbot.rag.extraction_schemas import (
    DocumentPermissionMetadata,
    ExtractedDocument,
    ExtractionManifest,
    ExtractionQualityResult,
    ExtractionRequest,
    ExtractionStatistics,
    ExtractionSummary,
    HeadingBlock,
    ListBlock,
    ParagraphBlock,
    ReferenceBlock,
    SourceProvenance,
    TableBlock,
    WarningBlock,
)


def _sample_stats(**overrides) -> ExtractionStatistics:
    data = {
        "raw_file_size_bytes": 2048,
        "extracted_char_count": 450,
        "extracted_word_count": 72,
        "heading_count": 2,
        "paragraph_count": 1,
        "list_count": 1,
        "table_count": 1,
        "warning_count": 1,
        "reference_count": 1,
        "footnote_count": 0,
        "content_block_count": 6,
        "page_count": None,
        "extraction_duration_seconds": 0.02,
        "extraction_warning_count": 0,
    }
    data.update(overrides)
    return ExtractionStatistics(**data)


def _sample_blocks():
    return (
        HeadingBlock(
            block_id="who_test_blk_0000",
            block_type="title",
            block_order=0,
            heading_hierarchy=("Test Diet Guide",),
            source_location="html:h1",
            original_text="Test Diet Guide",
            heading_level=1,
        ),
        HeadingBlock(
            block_id="who_test_blk_0001",
            block_type="heading",
            block_order=1,
            heading_hierarchy=("Test Diet Guide", "Sodium"),
            source_location="html:h2[1]",
            original_text="Sodium",
            heading_level=2,
        ),
        ParagraphBlock(
            block_id="who_test_blk_0002",
            block_order=2,
            heading_hierarchy=("Test Diet Guide", "Sodium"),
            source_location="html:p[2]",
            original_text="Limit salt intake to less than 5 g per day.",
        ),
        ListBlock(
            block_id="who_test_blk_0003",
            block_type="unordered_list",
            block_order=3,
            heading_hierarchy=("Test Diet Guide", "Sodium"),
            source_location="html:ul[3]",
            original_text="Avoid salty snacks\nUse potassium salt cautiously",
            items=("Avoid salty snacks", "Use potassium salt cautiously"),
            nesting_depths=(0, 0),
        ),
        TableBlock(
            block_id="who_test_blk_0004",
            block_order=4,
            heading_hierarchy=("Test Diet Guide", "Sodium"),
            source_location="html:table[4]",
            original_text="Nutrient | Limit\nSodium | < 2 g/day",
            headers=("Nutrient", "Limit"),
            rows=(("Sodium", "< 2 g/day"),),
        ),
        WarningBlock(
            block_id="who_test_blk_0005",
            block_order=5,
            heading_hierarchy=("Test Diet Guide", "Sodium"),
            source_location="html:div.warning[5]",
            original_text="Warning: Do not restrict fluids without medical advice.",
            severity_hint="warning",
        ),
        ReferenceBlock(
            block_id="who_test_blk_0006",
            block_order=6,
            heading_hierarchy=("Test Diet Guide", "Sodium"),
            source_location="html:aside.references[6]",
            original_text="[1] WHO Sodium Guideline 2025.",
            citation_index="1",
        ),
    )


def _sample_doc_kwargs() -> dict:
    blocks = _sample_blocks()
    return {
        "schema_version": "1.0.0",
        "source_id": "who_test_doc",
        "organization_id": "who",
        "document_title": "Test Diet Guide",
        "source_url": "https://www.who.int/test-diet",
        "official_document_url": "https://www.who.int/test-diet",
        "publication_date": date(2026, 1, 15),
        "last_updated_date": date(2026, 2, 1),
        "document_version": "1.0",
        "language": "en",
        "medical_domains": ("general_nutrition",),
        "target_audience": "general_public",
        "geographic_scope": "Global",
        "license_status": "CREATIVE_COMMONS_VERIFIED",
        "license_reference": "CC BY-NC-SA 3.0 IGO",
        "attribution_requirements": "WHO 2026",
        "usage_restrictions": ("Non-commercial use only",),
        "raw_file_path": "raw/who_test_doc.html",
        "raw_file_sha256": "a" * 64,
        "extraction_timestamp": "2026-12-17T00:00:00+00:00",
        "extraction_method": "html_beautifulsoup",
        "parser_version": "nutricare-extractor/1.0.0",
        "document_format": "html",
        "content_blocks": blocks,
        "statistics": _sample_stats(content_block_count=len(blocks)),
        "extraction_quality_status": "PASS",
        "clinical_review_status": "PENDING",
        "ingestion_allowed": False,
        "patient_facing_allowed": False,
        "clinical_use_allowed": False,
    }


def test_valid_extracted_document_and_json_roundtrip() -> None:
    doc = ExtractedDocument(**_sample_doc_kwargs())
    assert doc.source_id == "who_test_doc"
    assert doc.content_blocks[4].block_type == "table"
    raw_json = doc.model_dump_json()
    reloaded = ExtractedDocument.model_validate_json(raw_json)
    assert reloaded == doc
    assert isinstance(reloaded.content_blocks[4], TableBlock)

    with pytest.raises(ValidationError):
        doc.document_title = "Mutated"  # type: ignore[misc]


def test_provenance_request_and_permission_validation() -> None:
    req = ExtractionRequest(source_id="who_test_doc")
    assert req.force_reextract is False

    prov = SourceProvenance(
        source_id="who_test_doc",
        organization_id="who",
        document_title="Test",
        source_url="https://www.who.int/test",
        official_document_url="https://www.who.int/test",
        language="ta",
        medical_domains=("diabetes",),
        target_audience="general_public",
        geographic_scope="India",
        raw_file_path="raw/who_test_doc.html",
        raw_file_sha256="b" * 64,
    )
    assert prov.language == "ta"

    # Candidate processing permission requires verified license and extraction flag
    with pytest.raises(ValidationError):
        DocumentPermissionMetadata(
            license_status="UNKNOWN",
            candidate_review_processing_permitted=True,
        )


def test_invalid_blocks_ids_ordering_and_extra_fields_rejected() -> None:
    kw = _sample_doc_kwargs()
    kw["unexpected_extra_field"] = "bad"
    with pytest.raises(ValidationError):
        ExtractedDocument(**kw)

    # Gap in block_order
    blocks = list(_sample_blocks())
    blocks[1] = blocks[1].model_copy(update={"block_order": 9})
    kw2 = _sample_doc_kwargs()
    kw2["content_blocks"] = tuple(blocks)
    with pytest.raises(ValidationError):
        ExtractedDocument(**kw2)

    # Duplicate block_id
    blocks_dup = list(_sample_blocks())
    blocks_dup[1] = blocks_dup[1].model_copy(update={"block_id": "who_test_blk_0000"})
    kw3 = _sample_doc_kwargs()
    kw3["content_blocks"] = tuple(blocks_dup)
    with pytest.raises(ValidationError):
        ExtractedDocument(**kw3)


@pytest.mark.parametrize(
    "bad_override",
    [
        {"clinical_review_status": "APPROVED"},
        {"ingestion_allowed": True},
        {"patient_facing_allowed": True},
        {"clinical_use_allowed": True},
        {"source_id": "../bad"},
        {"raw_file_sha256": "not-sha"},
        {"source_url": "http://www.who.int/insecure"},
        {"publication_date": "17-12-2026"},
        {"language": "tanglish"},
    ],
)
def test_unauthorized_flags_and_unsafe_fields_rejected(bad_override: dict) -> None:
    kw = _sample_doc_kwargs()
    kw.update(bad_override)
    with pytest.raises(ValidationError):
        ExtractedDocument(**kw)


def test_quality_result_and_manifest_invariants() -> None:
    stats = _sample_stats()
    with pytest.raises(ValidationError):
        ExtractionQualityResult(
            source_id="who_test_doc",
            quality_status="PASS",
            failure_reasons=("should fail",),
            statistics=stats,
            is_technically_valid=True,
            requires_technical_review=False,
        )

    summary = ExtractionSummary(
        total_collected_documents=1,
        documents_permitted_for_extraction=1,
        successfully_extracted_pass=1,
        documents_requiring_technical_review=0,
        blocked_documents=0,
        failed_extractions=0,
        html_documents_extracted=1,
        pdf_documents_extracted=0,
        text_documents_extracted=0,
        total_extracted_characters=450,
        total_extracted_words=72,
        total_content_blocks=7,
        total_headings=2,
        total_paragraphs=1,
        total_lists=1,
        total_tables=1,
        total_warning_blocks=1,
        total_reference_blocks=1,
        pending_clinical_reviews=1,
        approved_clinical_reviews=0,
        eligible_for_production_ingestion=0,
    )
    manifest = ExtractionManifest(
        generated_at_utc="2026-12-17T00:00:00+00:00",
        parser_version="nutricare-extractor/1.0.0",
        candidate_review_dir="processed/candidate_review",
        extraction_metadata_dir="metadata/extraction",
        quality_status_definitions={"PASS": "Technical pass"},
        summary=summary,
    )
    assert manifest.summary.eligible_for_production_ingestion == 0
