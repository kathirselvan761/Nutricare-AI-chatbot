import pytest

from chatbot.rag.chunking_schemas import CleanedContentBlock, CleaningResult, TextPreservationResult
from chatbot.rag.section_builder import SectionBuilderError, build_medical_sections


def _make_cleaning_result() -> CleaningResult:
    blocks = (
        CleanedContentBlock(
            block_id="doc_sec_blk_0000",
            block_type="title",
            block_order=0,
            heading_hierarchy=("Hypertension",),
            source_location="h1",
            original_text="Hypertension",
            cleaned_text="Hypertension",
            heading_level=1,
        ),
        CleanedContentBlock(
            block_id="doc_sec_blk_0001",
            block_type="heading",
            block_order=1,
            heading_hierarchy=("Hypertension", "Diet"),
            source_location="h2[1]",
            original_text="Diet",
            cleaned_text="Diet",
            heading_level=2,
        ),
        # Immediate nested child H3 without empty H2-only prose
        CleanedContentBlock(
            block_id="doc_sec_blk_0002",
            block_type="heading",
            block_order=2,
            heading_hierarchy=("Hypertension", "Diet", "Sodium"),
            source_location="h3[2]",
            original_text="Sodium",
            cleaned_text="Sodium",
            heading_level=3,
        ),
        CleanedContentBlock(
            block_id="doc_sec_blk_0003",
            block_type="paragraph",
            block_order=3,
            heading_hierarchy=("Hypertension", "Diet", "Sodium"),
            source_location="p[3]",
            original_text="Reduce sodium below 2,300 mg/day.",
            cleaned_text="Reduce sodium below 2,300 mg/day.",
        ),
        CleanedContentBlock(
            block_id="doc_sec_blk_0004",
            block_type="warning",
            block_order=4,
            heading_hierarchy=("Hypertension", "Diet", "Sodium"),
            source_location="div.warn[4]",
            original_text="Warning: Monitor potassium in CKD.",
            cleaned_text="Warning: Monitor potassium in CKD.",
        ),
        CleanedContentBlock(
            block_id="doc_sec_blk_0005",
            block_type="reference",
            block_order=5,
            heading_hierarchy=("Hypertension", "Diet", "Sodium"),
            source_location="aside.ref[5]",
            original_text="[1] WHO Sodium Guideline.",
            cleaned_text="[1] WHO Sodium Guideline.",
            citation_index="1",
        ),
    )
    return CleaningResult(
        source_id="who_htn",
        organization_id="who",
        document_title="Hypertension",
        raw_file_sha256="a" * 64,
        extracted_document_sha256="b" * 64,
        cleaning_version="1.0",
        cleaned_timestamp="2026-12-17T00:00:00+00:00",
        cleaned_blocks=blocks,
        preservation_result=TextPreservationResult(source_id="who_htn", passed=True),
    )


def test_section_builder_preserves_hierarchy_warnings_and_full_coverage() -> None:
    cres = _make_cleaning_result()
    sections = build_medical_sections(cres)
    assert len(sections) == 2

    sec0 = sections[0]
    assert sec0.parent_heading == "Diet"
    assert sec0.section_heading == "Sodium"
    assert sec0.heading_path == ("Hypertension", "Diet", "Sodium")
    assert sec0.has_warning is True
    assert "doc_sec_blk_0004" in sec0.warning_block_ids

    sec_refs = sections[1]
    assert sec_refs.section_heading == "References"
    assert sec_refs.footnote_block_ids == ("doc_sec_blk_0005",)

    # 100% block ID coverage across sections without inventing headings or losing H1/H2 IDs
    covered = [bid for s in sections for bid in s.block_ids]
    assert covered == [b.block_id for b in cres.cleaned_blocks]


def test_section_builder_handles_title_only_doc_and_rejects_empty() -> None:
    no_h2 = CleaningResult(
        source_id="mplus_short",
        organization_id="medlineplus",
        document_title="Lactose Intolerance",
        raw_file_sha256="a" * 64,
        extracted_document_sha256="b" * 64,
        cleaning_version="1.0",
        cleaned_timestamp="2026-12-17T00:00:00+00:00",
        cleaned_blocks=(
            CleanedContentBlock(
                block_id="mplus_short_blk_0000",
                block_type="title",
                block_order=0,
                heading_hierarchy=("Lactose Intolerance",),
                source_location="h1",
                original_text="Lactose Intolerance",
                cleaned_text="Lactose Intolerance",
                heading_level=1,
            ),
            CleanedContentBlock(
                block_id="mplus_short_blk_0001",
                block_type="paragraph",
                block_order=1,
                heading_hierarchy=("Lactose Intolerance",),
                source_location="p[1]",
                original_text="Cannot digest lactose sugar easily.",
                cleaned_text="Cannot digest lactose sugar easily.",
            ),
        ),
        preservation_result=TextPreservationResult(source_id="mplus_short", passed=True),
    )
    sections = build_medical_sections(no_h2)
    assert len(sections) == 1
    assert sections[0].heading_path == ("Lactose Intolerance",)

    empty = CleaningResult(
        source_id="empty_sec",
        organization_id="who",
        document_title="Empty",
        raw_file_sha256="a" * 64,
        extracted_document_sha256="b" * 64,
        cleaning_version="1.0",
        cleaned_timestamp="2026-12-17T00:00:00+00:00",
        cleaned_blocks=(),
        preservation_result=TextPreservationResult(source_id="empty_sec", passed=True),
    )
    with pytest.raises(SectionBuilderError):
        build_medical_sections(empty)
