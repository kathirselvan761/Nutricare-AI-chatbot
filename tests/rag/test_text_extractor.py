from pathlib import Path
import pytest

from chatbot.rag.extraction_schemas import ListBlock, ReferenceBlock, TableBlock, WarningBlock
from chatbot.rag.text_extractor import (
    TextExtractionError,
    extract_text_content,
    extract_text_file,
)


_SAMPLE_MD = """# Hypertension Diet Guide

Maintain systolic BP < 120 mm Hg and diastolic BP < 80 mm Hg.

## Potassium Warning

> Warning: Avoid potassium salt substitutes if diagnosed with chronic kidney disease.

- Daily foods
  - Green leafy vegetables (கீரை)
  - Whole pulses
1. Check food labels
2. Limit sodium to 1.5-2.3 g/day

| Metric | Target |
|---|---|
| Sodium | <= 2,300 mg/day |
| Activity | >= 150 min/week |

```python
import os
# Not executed!
```

[^1]: WHO Salt Reduction Guidance.
"""


def test_markdown_and_tamil_text_with_line_provenance(tmp_path: Path) -> None:
    md_file = tmp_path / "guide.md"
    md_file.write_text(_SAMPLE_MD, encoding="utf-8")

    out = extract_text_file(md_file, source_id="md_htn")
    assert out.extracted_title == "Hypertension Diet Guide"
    all_text = "\n".join(b.original_text for b in out.content_blocks)
    assert "< 120 mm Hg" in all_text
    assert "கீரை" in all_text
    assert any(b.source_location.startswith("lines:") for b in out.content_blocks)

    warnings = [b for b in out.content_blocks if isinstance(b, WarningBlock)]
    assert any("Avoid potassium salt substitutes" in w.original_text for w in warnings)

    lists = [b for b in out.content_blocks if isinstance(b, ListBlock)]
    assert len(lists) == 2
    assert lists[0].nesting_depths == (0, 1, 1)

    tables = [b for b in out.content_blocks if isinstance(b, TableBlock)]
    assert len(tables) == 1
    assert tables[0].rows[0] == ("Sodium", "<= 2,300 mg/day")

    fns = [b for b in out.content_blocks if isinstance(b, ReferenceBlock)]
    assert len(fns) == 1
    assert fns[0].citation_index == "1"


def test_text_extractor_rejects_empty_binary_bad_utf8_and_size_limit(tmp_path: Path) -> None:
    empty_file = tmp_path / "empty.txt"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(TextExtractionError):
        extract_text_file(empty_file, source_id="empty_txt")

    bin_file = tmp_path / "bin.txt"
    bin_file.write_bytes(b"MZ\x90\x00binarypayload")
    with pytest.raises(TextExtractionError):
        extract_text_file(bin_file, source_id="bin_txt")

    bad_utf8 = tmp_path / "bad.txt"
    bad_utf8.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(TextExtractionError):
        extract_text_file(bad_utf8, source_id="bad_utf8")

    with pytest.raises(TextExtractionError):
        extract_text_content("Valid line\x07control", source_id="ctrl_txt")

    big_file = tmp_path / "big.txt"
    big_file.write_text("Salt limit < 5 g/day.\n" * 200, encoding="utf-8")
    with pytest.raises(TextExtractionError):
        extract_text_file(big_file, source_id="big_txt", max_input_file_bytes=100)
