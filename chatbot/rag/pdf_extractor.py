"""
NutriCare AI - Safe Offline PDF Medical Document Extractor.

Extracts page-indexed structured content blocks from permitted local PDF files
using PyMuPDF (`pymupdf`) without executing JavaScript/actions or performing OCR.
Detects encrypted files, image-only pages, empty pages, uncertain multi-column
reading order, and complex tables conservatively.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from chatbot.rag.content_structure import (
    ContentLimitError,
    RawExtractedElement,
    build_structured_blocks,
    contains_warning_cue,
    normalize_extracted_text,
)
from chatbot.rag.extraction_config import (
    MAX_CONTENT_BLOCKS,
    MAX_EXTRACTED_CHARS,
    MAX_INPUT_FILE_BYTES,
    MAX_PDF_PAGES,
)
from chatbot.rag.extraction_schemas import StructuredContentBlock


class PdfExtractionError(RuntimeError):
    """Raised when PDF signature, encryption, page limits, or parsing fails."""


@dataclass(frozen=True, slots=True)
class PdfExtractionOutput:
    """Raw structured output returned by the offline PyMuPDF parser."""

    extracted_title: str | None
    content_blocks: tuple[StructuredContentBlock, ...]
    warnings: tuple[str, ...]
    page_count: int
    empty_pages: tuple[int, ...]
    image_only_pages: tuple[int, ...]
    uncertain_order_pages: tuple[int, ...]
    raw_size_bytes: int
    duration_seconds: float


def _looks_like_heading(text: str) -> bool:
    """Conservative heuristic for short uppercase/titlecase single-line PDF headings."""
    stripped = text.strip()
    if "\n" in stripped or len(stripped) > 100 or len(stripped) < 3:
        return False
    if stripped.endswith((".", "!", "?", ";", ",")):
        return False
    words = stripped.split()
    if len(words) > 12:
        return False
    return stripped.istitle() or stripped.isupper()


def extract_pdf_file(
    file_path: Path,
    *,
    source_id: str,
    fallback_title: str | None = None,
    max_input_file_bytes: int = MAX_INPUT_FILE_BYTES,
    max_pdf_pages: int = MAX_PDF_PAGES,
    max_content_blocks: int = MAX_CONTENT_BLOCKS,
    max_extracted_chars: int = MAX_EXTRACTED_CHARS,
    timeout_seconds: float | None = None,
) -> PdfExtractionOutput:
    """
    Safely open and extract page-level blocks from a local PDF file via PyMuPDF.

    Does not perform OCR or execute embedded PDF actions/JavaScript.
    """
    start = time.monotonic()
    if not file_path.is_file():
        raise PdfExtractionError(f"PDF file does not exist: {file_path}")

    size = file_path.stat().st_size
    if size <= 0:
        raise PdfExtractionError("PDF file is empty.")
    if size > max_input_file_bytes:
        raise PdfExtractionError(
            f"PDF file size ({size} bytes) exceeds limit ({max_input_file_bytes} bytes)."
        )

    head = file_path.read_bytes()[:1024]
    if b"%PDF-1." not in head and b"%PDF-2." not in head:
        raise PdfExtractionError("Invalid PDF signature header.")

    try:
        doc = pymupdf.open(str(file_path))
    except Exception as error:
        raise PdfExtractionError(f"Failed to open PDF file safely: {error}") from None

    warnings: list[str] = [
        "PDF text extraction relies on layout block coordinates and does not guarantee reading order or table interpretation accuracy."
    ]
    empty_pages: list[int] = []
    image_only_pages: list[int] = []
    uncertain_order_pages: list[int] = []
    elements: list[RawExtractedElement] = []

    try:
        if doc.is_encrypted or getattr(doc, "needs_pass", False):
            raise PdfExtractionError("Encrypted or password-protected PDF is rejected.")

        page_count = len(doc)
        if page_count <= 0:
            raise PdfExtractionError("PDF contains zero pages.")
        if page_count > max_pdf_pages:
            raise PdfExtractionError(
                f"PDF page count ({page_count}) exceeds limit ({max_pdf_pages}); silent truncation prohibited."
            )

        meta_title = (doc.metadata or {}).get("title")
        extracted_title = normalize_extracted_text(meta_title or "") or None
        if not extracted_title and fallback_title:
            extracted_title = normalize_extracted_text(fallback_title) or None

        for page_idx in range(page_count):
            if timeout_seconds is not None and (time.monotonic() - start) > timeout_seconds:
                raise PdfExtractionError(
                    f"PDF parsing exceeded timeout limit ({timeout_seconds}s)."
                )

            page_num = page_idx + 1
            page = doc[page_idx]
            raw_blocks = page.get_text("blocks", sort=False)

            text_blocks: list[tuple[float, float, float, float, str, int]] = []
            for item in raw_blocks:
                x0, y0, x1, y1, blk_text, blk_no, blk_type = item[:7]
                if blk_type != 0:
                    continue
                norm = normalize_extracted_text(blk_text)
                if norm:
                    text_blocks.append((float(x0), float(y0), float(x1), float(y1), norm, int(blk_no)))

            if not text_blocks:
                images = page.get_images(full=False)
                if images:
                    image_only_pages.append(page_num)
                    warnings.append(
                        f"Page {page_num} contains image objects with no extractable text (OCR not enabled in STEP 12.6)."
                    )
                else:
                    empty_pages.append(page_num)
                    warnings.append(f"Page {page_num} contains no extractable text.")
                continue

            # Detect multi-column reading-order ambiguity heuristically via line coordinates.
            span_lefts: list[float] = []
            try:
                page_dict = page.get_text("dict")
                for b in page_dict.get("blocks", ()):
                    if b.get("type") != 0:
                        continue
                    for line in b.get("lines", ()):
                        for span in line.get("spans", ()):
                            if normalize_extracted_text(span.get("text", "")):
                                bbox = span.get("bbox")
                                if bbox:
                                    span_lefts.append(float(bbox[0]))
            except Exception:
                span_lefts = [b[0] for b in text_blocks]

            if page.rect.width > 0 and span_lefts:
                left_side = [x for x in span_lefts if x < page.rect.width * 0.4]
                right_side = [x for x in span_lefts if x >= page.rect.width * 0.45]
                if left_side and right_side:
                    uncertain_order_pages.append(page_num)
                    warnings.append(
                        f"Page {page_num} exhibits multi-column text coordinates; reading order flagged for review."
                    )

            # Sort conservatively top-to-bottom, then left-to-right.
            text_blocks.sort(key=lambda b: (round(b[1], 1), round(b[0], 1)))

            for block_order_on_page, blk in enumerate(text_blocks):
                blk_text = blk[4]
                loc = f"pdf:page:{page_num}:block:{block_order_on_page}"
                if extracted_title is None and page_num == 1 and block_order_on_page == 0:
                    extracted_title = blk_text
                    continue

                if _looks_like_heading(blk_text):
                    elements.append(
                        RawExtractedElement(
                            kind="heading",
                            text=blk_text,
                            source_location=loc,
                            heading_level=2,
                            structural_metadata={"page": page_num, "block_index": block_order_on_page},
                        )
                    )
                elif contains_warning_cue(blk_text) and ("warning" in blk_text.lower() or "caution" in blk_text.lower()):
                    elements.append(
                        RawExtractedElement(
                            kind="warning",
                            text=blk_text,
                            source_location=loc,
                            severity_hint="caution",
                            structural_metadata={"page": page_num, "block_index": block_order_on_page},
                        )
                    )
                else:
                    elements.append(
                        RawExtractedElement(
                            kind="paragraph",
                            text=blk_text,
                            source_location=loc,
                            structural_metadata={"page": page_num, "block_index": block_order_on_page},
                        )
                    )

            # Attempt conservative table detection when available without trusting accuracy.
            find_tables = getattr(page, "find_tables", None)
            if callable(find_tables):
                try:
                    found_tables = find_tables()
                    tables = getattr(found_tables, "tables", ()) or ()
                except Exception:
                    tables = ()
                for tbl_idx, tbl in enumerate(tables):
                    extracted_rows = tbl.extract() or []
                    cleaned_rows = [
                        tuple(normalize_extracted_text(cell or "") for cell in row)
                        for row in extracted_rows
                        if any(normalize_extracted_text(cell or "") for cell in row)
                    ]
                    if len(cleaned_rows) >= 2:
                        warnings.append(
                            f"PDF table detected on page {page_num}; complex table structure flagged for review."
                        )
                        headers = cleaned_rows[0]
                        body_rows = cleaned_rows[1:]
                        rendered = "\n".join(" | ".join(r) for r in cleaned_rows)
                        elements.append(
                            RawExtractedElement(
                                kind="table",
                                text=rendered,
                                source_location=f"pdf:page:{page_num}:table:{tbl_idx}",
                                headers=headers,
                                rows=tuple(body_rows),
                                complex_structure_flag=True,
                                structural_metadata={"page": page_num, "table_index": tbl_idx},
                            )
                        )

        if not elements:
            raise PdfExtractionError("PDF yielded no extractable text blocks across all pages.")

        try:
            blocks = build_structured_blocks(
                source_id=source_id,
                document_title=extracted_title,
                elements=elements,
                title_source_location="pdf:metadata_or_page1",
                max_content_blocks=max_content_blocks,
                max_extracted_chars=max_extracted_chars,
            )
        except ContentLimitError as error:
            raise PdfExtractionError(str(error)) from None

        return PdfExtractionOutput(
            extracted_title=extracted_title,
            content_blocks=blocks,
            warnings=tuple(dict.fromkeys(warnings)),
            page_count=page_count,
            empty_pages=tuple(empty_pages),
            image_only_pages=tuple(image_only_pages),
            uncertain_order_pages=tuple(uncertain_order_pages),
            raw_size_bytes=size,
            duration_seconds=time.monotonic() - start,
        )
    finally:
        doc.close()
