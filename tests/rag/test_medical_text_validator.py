from chatbot.rag.chunking_schemas import CleanedContentBlock
from chatbot.rag.medical_text_validator import validate_text_preservation
from tests.rag.test_medical_text_cleaner import _sample_extracted_doc


def _to_cleaned(doc, override_index: int | None = None, override_text: str | None = None) -> tuple[CleanedContentBlock, ...]:
    out: list[CleanedContentBlock] = []
    for idx, b in enumerate(doc.content_blocks):
        txt = override_text if idx == override_index and override_text is not None else b.original_text
        out.append(
            CleanedContentBlock(
                block_id=b.block_id,
                block_type=b.block_type,
                block_order=b.block_order,
                heading_hierarchy=b.heading_hierarchy,
                source_location=b.source_location,
                original_text=b.original_text,
                cleaned_text=txt,
                cleaned_items=getattr(b, "items", ()),
                nesting_depths=getattr(b, "nesting_depths", ()),
                cleaned_headers=getattr(b, "headers", ()),
                cleaned_rows=getattr(b, "rows", ()),
            )
        )
    return tuple(out)


def test_preservation_detects_missing_numbers_inequalities_negations_and_tamil() -> None:
    doc = _sample_extracted_doc()

    # Exact match passes
    assert validate_text_preservation(doc, _to_cleaned(doc)).passed is True

    # Dropping number / inequality / negation triggers failure
    bad_num = _to_cleaned(doc, override_index=1, override_text="Limit sodium. Do not skip insulin.")
    res_num = validate_text_preservation(doc, bad_num)
    assert res_num.passed is False
    assert res_num.missing_numbers_or_units

    bad_neg = _to_cleaned(doc, override_index=1, override_text="Limit sodium < 2,300 mg/day and HbA1c <= 7.0%. Skip insulin.")
    res_neg = validate_text_preservation(doc, bad_neg)
    assert res_neg.passed is False
    assert "do not" in [x.lower() for x in res_neg.missing_negations]

    # Stripping Tamil text triggers failure
    bad_tamil = _to_cleaned(doc, override_index=2, override_text="Translated to English without permission.")
    res_tamil = validate_text_preservation(doc, bad_tamil)
    assert res_tamil.passed is False
    assert res_tamil.tamil_script_preserved is False
