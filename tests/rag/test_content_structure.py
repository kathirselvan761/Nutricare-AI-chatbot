import pytest

from chatbot.rag.content_structure import (
    ContentLimitError,
    RawExtractedElement,
    build_structured_blocks,
    compute_block_statistics,
    normalize_extracted_text,
)


def test_build_structured_blocks_preserves_hierarchy_and_context_duplicates() -> None:
    elements = [
        RawExtractedElement(
            kind="heading",
            text="Diabetes",
            source_location="h2[1]",
            heading_level=2,
        ),
        RawExtractedElement(
            kind="paragraph",
            text="Consult a clinician before fasting if pregnant or aged >= 65.",
            source_location="p[2]",
        ),
        RawExtractedElement(
            kind="heading",
            text="Chronic Kidney Disease",
            source_location="h2[3]",
            heading_level=2,
        ),
        # Same medical precaution under a distinct heading must NOT be deduplicated away
        RawExtractedElement(
            kind="paragraph",
            text="Consult a clinician before fasting if pregnant or aged >= 65.",
            source_location="p[4]",
        ),
        RawExtractedElement(
            kind="ordered_list",
            text="Step 1\nStep 2",
            source_location="ol[5]",
            items=("Measure BP < 140/90 mm Hg", "Limit salt <= 5 g/day"),
            nesting_depths=(0, 0),
        ),
        RawExtractedElement(
            kind="warning",
            text="Contraindicated in severe hyperkalemia (> 5.5 mEq/L).",
            source_location="div.warn[6]",
            severity_hint="warning",
        ),
        RawExtractedElement(
            kind="footnote",
            text="WHO Potassium Intake Guideline.",
            source_location="fn[7]",
            citation_index="1",
        ),
    ]
    blocks = build_structured_blocks("who_sample", "WHO Clinical Guide", elements)
    assert len(blocks) == 8
    assert [b.block_order for b in blocks] == list(range(8))
    assert blocks[2].heading_hierarchy == ("WHO Clinical Guide", "Diabetes")
    assert blocks[4].heading_hierarchy == ("WHO Clinical Guide", "Chronic Kidney Disease")
    assert blocks[2].original_text == blocks[4].original_text
    assert "> 5.5 mEq/L" in blocks[6].original_text

    stats = compute_block_statistics(blocks, raw_file_size_bytes=512, duration_seconds=0.01)
    assert stats["heading_count"] == 3
    assert stats["paragraph_count"] == 2
    assert stats["list_count"] == 1
    assert stats["warning_count"] == 1
    assert stats["footnote_count"] == 1


def test_normalize_keeps_tamil_numbers_and_inequalities_intact() -> None:
    raw = "சர்க்கரை அளவு\xa0<= 10%\r\nமற்றும்\u200b உப்பு < 5\t\tg/day  ஆகும்."
    norm = normalize_extracted_text(raw)
    assert norm == "சர்க்கரை அளவு <= 10%\nமற்றும் உப்பு < 5 g/day ஆகும்."


def test_limit_enforcement_never_silently_truncates() -> None:
    elements = [
        RawExtractedElement(
            kind="paragraph",
            text="Sodium limit is < 2,000 mg/day. " * 20,
            source_location="p[1]",
        )
    ]
    with pytest.raises(ContentLimitError):
        build_structured_blocks(
            "limit_doc",
            "Title",
            elements,
            max_extracted_chars=50,
        )

    many_elements = [
        RawExtractedElement(kind="paragraph", text=f"Item {idx}", source_location=f"p[{idx}]")
        for idx in range(5)
    ]
    with pytest.raises(ContentLimitError):
        build_structured_blocks(
            "limit_doc_blocks",
            "Title",
            many_elements,
            max_content_blocks=3,
        )
