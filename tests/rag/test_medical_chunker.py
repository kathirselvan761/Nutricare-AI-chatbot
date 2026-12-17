from datetime import date
import pytest

from chatbot.rag.chunking_config import ChunkingConfig
from chatbot.rag.chunking_schemas import CleanedContentBlock, CleaningResult, TextPreservationResult
from chatbot.rag.medical_chunker import MedicalChunkingError, chunk_document_sections
from chatbot.rag.section_builder import build_medical_sections
from chatbot.rag.source_schemas import MedicalDocumentMetadata


def _reg_doc(source_id: str = "cdc_chunk_test") -> MedicalDocumentMetadata:
    return MedicalDocumentMetadata(
        source_id=source_id,
        organization_id="cdc",
        document_title="Blood Pressure Nutrition",
        document_type="html",
        source_url="https://www.cdc.gov/high-blood-pressure/about/index.html",
        official_document_url="https://www.cdc.gov/high-blood-pressure/about/index.html",
        publication_date=date(2024, 5, 15),
        document_version="1.0",
        language="en",
        medical_domains=("hypertension", "general_nutrition"),
        target_audience="general_public",
        geographic_scope="United States",
        local_file_path=f"raw/{source_id}.html",
        file_sha256="a" * 64,
        license_status="PUBLIC_DOMAIN_VERIFIED",
        license_reference="CDC Public Domain",
        usage_permission_verified=True,
        source_authenticity_verified=True,
    )


def test_section_aware_chunking_keeps_intro_with_list_tables_and_deterministic_ids() -> None:
    blocks = (
        CleanedContentBlock(
            block_id="cdc_c_blk_0000",
            block_type="title",
            block_order=0,
            heading_hierarchy=("Blood Pressure Nutrition",),
            source_location="h1",
            original_text="Blood Pressure Nutrition",
            cleaned_text="Blood Pressure Nutrition",
            heading_level=1,
        ),
        CleanedContentBlock(
            block_id="cdc_c_blk_0001",
            block_type="heading",
            block_order=1,
            heading_hierarchy=("Blood Pressure Nutrition", "Dietary Targets"),
            source_location="h2[1]",
            original_text="Dietary Targets",
            cleaned_text="Dietary Targets",
            heading_level=2,
        ),
        CleanedContentBlock(
            block_id="cdc_c_blk_0002",
            block_type="paragraph",
            block_order=2,
            heading_hierarchy=("Blood Pressure Nutrition", "Dietary Targets"),
            source_location="p[2]",
            original_text="According to clinical guidance, reduce sodium with these steps:",
            cleaned_text="According to clinical guidance, reduce sodium with these steps:",
        ),
        CleanedContentBlock(
            block_id="cdc_c_blk_0003",
            block_type="unordered_list",
            block_order=3,
            heading_hierarchy=("Blood Pressure Nutrition", "Dietary Targets"),
            source_location="ul[3]",
            original_text="Limit salt < 5 g/day\nDo not add extra table salt",
            cleaned_text="Limit salt < 5 g/day\nDo not add extra table salt",
            cleaned_items=("Limit salt < 5 g/day", "Do not add extra table salt"),
            nesting_depths=(0, 0),
        ),
        CleanedContentBlock(
            block_id="cdc_c_blk_0004",
            block_type="warning",
            block_order=4,
            heading_hierarchy=("Blood Pressure Nutrition", "Dietary Targets"),
            source_location="div.warn[4]",
            original_text="Warning: Seek emergency care if BP >= 180/120 mm Hg.",
            cleaned_text="Warning: Seek emergency care if BP >= 180/120 mm Hg.",
        ),
        CleanedContentBlock(
            block_id="cdc_c_blk_0005",
            block_type="paragraph",
            block_order=5,
            heading_hierarchy=("Blood Pressure Nutrition", "Dietary Targets"),
            source_location="p[5]",
            original_text=(
                " ".join(
                    f"Sentence {i}: Maintain systolic blood pressure below 120 mm Hg and exercise {150 + i} minutes weekly."
                    for i in range(1, 18)
                )
            ),
            cleaned_text=(
                " ".join(
                    f"Sentence {i}: Maintain systolic blood pressure below 120 mm Hg and exercise {150 + i} minutes weekly."
                    for i in range(1, 18)
                )
            ),
        ),
        CleanedContentBlock(
            block_id="cdc_c_blk_0006",
            block_type="table",
            block_order=6,
            heading_hierarchy=("Blood Pressure Nutrition", "Dietary Targets"),
            source_location="table[6]",
            original_text="Category | Systolic\nNormal | < 120 mm Hg\nElevated | 120-129 mm Hg\nStage 1 | 130-139 mm Hg",
            cleaned_text="Category | Systolic\nNormal | < 120 mm Hg\nElevated | 120-129 mm Hg\nStage 1 | 130-139 mm Hg",
            cleaned_headers=("Category", "Systolic"),
            cleaned_rows=(
                ("Normal", "< 120 mm Hg"),
                ("Elevated", "120-129 mm Hg"),
                ("Stage 1", "130-139 mm Hg"),
            ),
        ),
    )
    cres1 = CleaningResult(
        source_id="cdc_chunk_test",
        organization_id="cdc",
        document_title="Blood Pressure Nutrition",
        raw_file_sha256="a" * 64,
        extracted_document_sha256="b" * 64,
        cleaning_version="1.0",
        cleaned_timestamp="2026-12-17T01:00:00+00:00",
        cleaned_blocks=blocks,
        preservation_result=TextPreservationResult(source_id="cdc_chunk_test", passed=True),
    )
    # Different timestamp must yield IDENTICAL chunk IDs and texts
    cres2 = cres1.model_copy(update={"cleaned_timestamp": "2026-12-17T23:59:59+00:00"})

    sections = build_medical_sections(cres1)
    reg_doc = _reg_doc()
    c1 = chunk_document_sections(
        cleaning_result=cres1,
        sections=sections,
        registry_doc=reg_doc,
        license_reference="CDC Public Domain",
        attribution_requirements="CDC",
        usage_restrictions=("Attribution required",),
        refresh_requirements=None,
    )
    c2 = chunk_document_sections(
        cleaning_result=cres2,
        sections=build_medical_sections(cres2),
        registry_doc=reg_doc,
        license_reference="CDC Public Domain",
        attribution_requirements="CDC",
        usage_restrictions=("Attribution required",),
        refresh_requirements=None,
    )
    assert [x.chunk_id for x in c1] == [x.chunk_id for x in c2]
    assert len(c1) >= 2
    assert any("According to clinical guidance, reduce sodium with these steps:" in x.chunk_text and "Limit salt < 5 g/day" in x.chunk_text for x in c1)
    assert any("Category | Systolic" in x.chunk_text and "120-129 mm Hg" in x.chunk_text for x in c1)
    assert all(x.warning_context for x in c1)
    assert all("[Blood Pressure Nutrition > Dietary Targets]" in x.chunk_text for x in c1)


def test_oversized_indivisible_content_marks_review_required_without_truncation() -> None:
    huge_sentence = "Keep fasting glucose controlled with balanced nutrition " + ("and regular monitoring " * 80) + "every day."
    cres = CleaningResult(
        source_id="cdc_huge_sent",
        organization_id="cdc",
        document_title="Blood Pressure Nutrition",
        raw_file_sha256="a" * 64,
        extracted_document_sha256="b" * 64,
        cleaning_version="1.0",
        cleaned_timestamp="2026-12-17T00:00:00+00:00",
        cleaned_blocks=(
            CleanedContentBlock(
                block_id="cdc_huge_blk_0000",
                block_type="title",
                block_order=0,
                heading_hierarchy=("Blood Pressure Nutrition",),
                source_location="h1",
                original_text="Blood Pressure Nutrition",
                cleaned_text="Blood Pressure Nutrition",
                heading_level=1,
            ),
            CleanedContentBlock(
                block_id="cdc_huge_blk_0001",
                block_type="paragraph",
                block_order=1,
                heading_hierarchy=("Blood Pressure Nutrition",),
                source_location="p[1]",
                original_text=huge_sentence,
                cleaned_text=huge_sentence,
            ),
        ),
        preservation_result=TextPreservationResult(source_id="cdc_huge_sent", passed=True),
    )
    chunks = chunk_document_sections(
        cleaning_result=cres,
        sections=build_medical_sections(cres),
        registry_doc=_reg_doc("cdc_huge_sent"),
        license_reference="CDC Public Domain",
        attribution_requirements="CDC",
        usage_restrictions=("Attribution required",),
        refresh_requirements=None,
    )
    assert len(chunks) == 1
    assert "every day." in chunks[0].chunk_text  # Never truncated silently
    assert chunks[0].quality_status == "REVIEW_REQUIRED"

    # Cross-document section rejection
    wrong_sec = build_medical_sections(cres)[0].model_copy(update={"source_id": "other_doc"})
    with pytest.raises(MedicalChunkingError):
        chunk_document_sections(
            cleaning_result=cres,
            sections=(wrong_sec,),
            registry_doc=_reg_doc("cdc_huge_sent"),
            license_reference="CDC Public Domain",
            attribution_requirements="CDC",
            usage_restrictions=(),
            refresh_requirements=None,
        )
