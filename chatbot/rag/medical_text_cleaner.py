"""
NutriCare AI - Conservative Medical Text Cleaner.

Performs reversible-audited, deterministic whitespace and Unicode NFC cleanup on
extracted medical content blocks while strictly preserving original extracted text,
numbers, decimal points, ranges, inequalities, units, negations, contraindications,
Tamil script, list items, table headers/cells, footnotes, and safety warnings.

Never paraphrases, summarizes, translates, converts units, or removes medical claims.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from datetime import datetime, timezone

from chatbot.rag.chunking_config import CHUNKING_SCHEMA_VERSION, CLEANING_CONFIG_VERSION
from chatbot.rag.chunking_schemas import (
    CleanedContentBlock,
    CleaningOperation,
    CleaningResult,
    TextPreservationResult,
)
from chatbot.rag.extraction_schemas import (
    ExtractedDocument,
    HeadingBlock,
    ListBlock,
    ReferenceBlock,
    TableBlock,
    WarningBlock,
)
from chatbot.rag.medical_text_validator import validate_text_preservation


_ZERO_WIDTH_RE = re.compile(r"[\u200b\ufeff\u200e\u200f]")
_SPACE_VARIANTS_RE = re.compile(r"[\xa0\u202f\u2007\u2009\u200a]")
_HORIZONTAL_WS_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class MedicalTextCleaningError(RuntimeError):
    """Raised when medical text cleaning detects unsafe loss or invalid input."""


def _clean_single_string(text: str) -> str:
    """Apply conservative Unicode NFC + whitespace cleanup without altering meaning."""
    # Step 1: NFC normalization preserves Tamil vowel/consonant composition safely
    out = unicodedata.normalize("NFC", text)
    # Step 2: normalize line endings
    out = out.replace("\r\n", "\n").replace("\r", "\n")
    # Step 3: replace non-breaking/narrow no-break spaces with standard ASCII space
    out = _SPACE_VARIANTS_RE.sub(" ", out)
    # Step 4: drop zero-width invisible markers
    out = _ZERO_WIDTH_RE.sub("", out)
    # Step 5: strip non-content ASCII control chars (< 32 except tab and newline)
    out = "".join(ch for ch in out if ord(ch) >= 32 or ch in ("\n", "\t"))
    # Step 6: collapse horizontal whitespace per line while keeping newlines intact
    cleaned_lines = [
        _HORIZONTAL_WS_RE.sub(" ", line).strip() for line in out.split("\n")
    ]
    out = "\n".join(cleaned_lines)
    out = _MULTI_NEWLINE_RE.sub("\n\n", out).strip()
    return out


def compute_extracted_document_sha256(extracted_doc_json_bytes: bytes) -> str:
    """Compute canonical SHA256 digest of the extracted candidate-review file."""
    return hashlib.sha256(extracted_doc_json_bytes).hexdigest()


def clean_extracted_document(
    extracted_doc: ExtractedDocument,
    *,
    extracted_document_sha256: str,
    cleaning_version: str = CLEANING_CONFIG_VERSION,
) -> CleaningResult:
    """
    Clean an ExtractedDocument conservatively while auditing every block change
    and validating strict preservation against original text.
    """
    if not extracted_doc.content_blocks:
        raise MedicalTextCleaningError(
            f"Cannot clean document '{extracted_doc.source_id}' with zero content blocks."
        )

    cleaned_blocks: list[CleanedContentBlock] = []
    all_ops: list[CleaningOperation] = []
    warnings: list[str] = []

    for blk in extracted_doc.content_blocks:
        orig_text = blk.original_text
        cleaned_text = _clean_single_string(orig_text)

        # Fail-safe fallback: never let cleanup produce an empty string from non-empty source
        if not cleaned_text:
            cleaned_text = orig_text.strip() or orig_text
            warnings.append(
                f"Block {blk.block_id} reverted to original text to prevent accidental emptying."
            )

        cleaned_items: tuple[str, ...] = ()
        nesting_depths: tuple[int, ...] = ()
        cleaned_headers: tuple[str, ...] = ()
        cleaned_rows: tuple[tuple[str, ...], ...] = ()
        caption: str | None = None
        complex_flag = False
        severity_hint: str | None = None
        citation_index: str | None = None
        heading_level: int | None = None

        if isinstance(blk, HeadingBlock):
            heading_level = blk.heading_level
        elif isinstance(blk, ListBlock):
            cleaned_items = tuple(
                _clean_single_string(it) or it.strip() for it in blk.items
            )
            nesting_depths = blk.nesting_depths
        elif isinstance(blk, TableBlock):
            cleaned_headers = tuple(_clean_single_string(h) for h in blk.headers)
            cleaned_rows = tuple(
                tuple(_clean_single_string(c) for c in row) for row in blk.rows
            )
            caption = _clean_single_string(blk.caption) if blk.caption else None
            complex_flag = blk.complex_structure_flag
        elif isinstance(blk, WarningBlock):
            severity_hint = blk.severity_hint
        elif isinstance(blk, ReferenceBlock):
            citation_index = blk.citation_index

        changed = cleaned_text != orig_text
        op = CleaningOperation(
            operation_name="conservative_nfc_whitespace_normalize",
            block_id=blk.block_id,
            description=(
                "Applied Unicode NFC, normalized line breaks/NBSP, removed invisible control markers, "
                "and preserved medical numerals, units, negations, lists, tables, and Tamil text."
            ),
            chars_before=len(orig_text),
            chars_after=len(cleaned_text),
            changed=changed,
        )
        all_ops.append(op)

        cleaned_heading_hierarchy = tuple(
            _clean_single_string(h) or h for h in blk.heading_hierarchy
        )

        cleaned_blocks.append(
            CleanedContentBlock(
                block_id=blk.block_id,
                block_type=blk.block_type,
                block_order=blk.block_order,
                heading_hierarchy=cleaned_heading_hierarchy,
                source_location=blk.source_location,
                original_text=orig_text,
                cleaned_text=cleaned_text,
                cleaned_items=cleaned_items,
                nesting_depths=nesting_depths,
                cleaned_headers=cleaned_headers,
                cleaned_rows=cleaned_rows,
                caption=caption,
                complex_structure_flag=complex_flag,
                severity_hint=severity_hint,
                citation_index=citation_index,
                heading_level=heading_level,
                operations=(op,),
                changed=changed,
            )
        )

    preservation: TextPreservationResult = validate_text_preservation(
        extracted_doc,
        tuple(cleaned_blocks),
    )

    requires_review = False
    if not preservation.passed:
        # Retain original text defensively if any meaning-altering loss is flagged
        requires_review = True
        warnings.extend(preservation.flags)

    if extracted_doc.clinical_review_status == "REJECTED":
        raise MedicalTextCleaningError(
            "Cannot process clinically rejected document."
        )

    review_status = (
        "IN_REVIEW" if extracted_doc.clinical_review_status == "IN_REVIEW" else "PENDING"
    )

    return CleaningResult(
        schema_version=CHUNKING_SCHEMA_VERSION,
        source_id=extracted_doc.source_id,
        organization_id=extracted_doc.organization_id,
        document_title=extracted_doc.document_title,
        raw_file_sha256=extracted_doc.raw_file_sha256,
        extracted_document_sha256=extracted_document_sha256,
        cleaning_version=cleaning_version,
        cleaned_timestamp=datetime.now(timezone.utc).isoformat(),
        cleaned_blocks=tuple(cleaned_blocks),
        operations=tuple(all_ops),
        preservation_result=preservation,
        requires_review=requires_review,
        cleaning_warnings=tuple(dict.fromkeys(warnings)),
        clinical_review_status=review_status,
        ingestion_allowed=False,
        patient_facing_allowed=False,
    )
