"""
NutriCare AI - Structured Medical Content Block Representation.

Converts normalized parser elements into ordered, provenance-tagged Pydantic
content blocks while preserving medical numbers, units, inequalities, negations,
exceptions, contraindications, lists, tables, and heading hierarchy.

Minimal whitespace normalization only. Never summarizes, translates,
rewrites recommendations, or converts measurement units.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from chatbot.rag.extraction_config import MAX_CONTENT_BLOCKS, MAX_EXTRACTED_CHARS
from chatbot.rag.extraction_schemas import (
    ContentBlockType,
    HeadingBlock,
    ListBlock,
    ParagraphBlock,
    ReferenceBlock,
    StructuredContentBlock,
    TableBlock,
    WarningBlock,
)


_HORIZONTAL_WS_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

WARNING_CUE_PATTERNS = (
    "warning",
    "caution",
    "important:",
    "seek immediate medical",
    "call emergency",
    "call 911",
    "call 999",
    "contraindicat",
    "do not take",
    "avoid taking",
    "side effect",
    "allergic reaction",
    "anaphylaxis",
    "emergency",
)


class ContentLimitError(ValueError):
    """Raised when extracted text or content blocks exceed safety bounds."""


@dataclass(frozen=True, slots=True)
class RawExtractedElement:
    """Parser-neutral intermediate representation of one medical content unit."""

    kind: ContentBlockType
    text: str
    source_location: str
    heading_level: int = 2
    items: tuple[str, ...] = ()
    nesting_depths: tuple[int, ...] = ()
    headers: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()
    caption: str | None = None
    complex_structure_flag: bool = False
    severity_hint: str | None = None
    citation_index: str | None = None
    structural_metadata: dict[str, str | int | float | bool | None] = field(
        default_factory=dict
    )


def normalize_extracted_text(text: str) -> str:
    """
    Apply minimal extraction-only whitespace cleanup without altering meaning.

    Preserves Unicode (including Tamil script), decimal numbers, units,
    ranges, inequality symbols (<, >, <=, >=, ≤, ≥), percentages, and
    negative clinical phrases verbatim.
    """
    if not isinstance(text, str):
        return ""
    cleaned = (
        text.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\xa0", " ")
        .replace("\u200b", "")
    )
    lines = [_HORIZONTAL_WS_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def contains_warning_cue(text: str) -> bool:
    """Return True when prose contains explicit clinical safety/warning cues."""
    lowered = text.lower()
    return any(cue in lowered for cue in WARNING_CUE_PATTERNS)


def build_structured_blocks(
    source_id: str,
    document_title: str | None,
    elements: Sequence[RawExtractedElement],
    *,
    title_source_location: str = "document:title",
    max_content_blocks: int = MAX_CONTENT_BLOCKS,
    max_extracted_chars: int = MAX_EXTRACTED_CHARS,
) -> tuple[StructuredContentBlock, ...]:
    """
    Transform intermediate parser items into strictly ordered typed blocks.

    Never drops duplicate-looking medical precautions in distinct headings and
    never silently truncates above configured character or block ceilings.
    """
    blocks: list[StructuredContentBlock] = []
    heading_stack: list[tuple[int, str]] = []
    total_chars = 0
    order_idx = 0

    def _next_block_id() -> str:
        return f"{source_id}_blk_{order_idx:04d}"

    def _append_block(block: StructuredContentBlock, block_text: str) -> None:
        nonlocal order_idx, total_chars
        total_chars += len(block_text)
        if total_chars > max_extracted_chars:
            raise ContentLimitError(
                f"Extracted text ({total_chars} chars) exceeds limit ({max_extracted_chars}); "
                "silent truncation is prohibited."
            )
        if len(blocks) >= max_content_blocks:
            raise ContentLimitError(
                f"Extracted block count exceeds limit ({max_content_blocks}); "
                "silent truncation is prohibited."
            )
        blocks.append(block)
        order_idx += 1

    normalized_title = normalize_extracted_text(document_title or "")
    if normalized_title:
        heading_stack.append((1, normalized_title))
        _append_block(
            HeadingBlock(
                block_id=_next_block_id(),
                block_type="title",
                block_order=order_idx,
                heading_hierarchy=(normalized_title,),
                source_location=title_source_location,
                original_text=normalized_title,
                heading_level=1,
                structural_metadata={"tag": "h1"},
            ),
            normalized_title,
        )

    for item in elements:
        norm_text = normalize_extracted_text(item.text)
        if not norm_text:
            continue

        if item.kind == "title":
            if normalized_title and norm_text == normalized_title:
                continue
            level = 1
            heading_stack = [(1, norm_text)]
            hierarchy = tuple(h_text for _, h_text in heading_stack)
            _append_block(
                HeadingBlock(
                    block_id=_next_block_id(),
                    block_type="title",
                    block_order=order_idx,
                    heading_hierarchy=hierarchy,
                    source_location=item.source_location,
                    original_text=norm_text,
                    heading_level=level,
                    structural_metadata=dict(item.structural_metadata),
                ),
                norm_text,
            )
            continue

        if item.kind == "heading":
            level = max(1, min(6, int(item.heading_level)))
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, norm_text))
            hierarchy = tuple(h_text for _, h_text in heading_stack)
            _append_block(
                HeadingBlock(
                    block_id=_next_block_id(),
                    block_type="heading",
                    block_order=order_idx,
                    heading_hierarchy=hierarchy,
                    source_location=item.source_location,
                    original_text=norm_text,
                    heading_level=level,
                    structural_metadata=dict(item.structural_metadata),
                ),
                norm_text,
            )
            continue

        hierarchy = tuple(h_text for _, h_text in heading_stack)

        if item.kind in ("ordered_list", "unordered_list"):
            norm_items = tuple(
                text for text in (normalize_extracted_text(i) for i in item.items) if text
            )
            if not norm_items:
                continue
            depths = (
                item.nesting_depths[: len(norm_items)]
                if len(item.nesting_depths) == len(item.items)
                else ()
            )
            rendered = "\n".join(norm_items)
            _append_block(
                ListBlock(
                    block_id=_next_block_id(),
                    block_type=item.kind,
                    block_order=order_idx,
                    heading_hierarchy=hierarchy,
                    source_location=item.source_location,
                    original_text=rendered,
                    items=norm_items,
                    nesting_depths=depths,
                    structural_metadata=dict(item.structural_metadata),
                ),
                rendered,
            )
            continue

        if item.kind == "table":
            norm_headers = tuple(normalize_extracted_text(h) for h in item.headers)
            norm_rows = tuple(
                tuple(normalize_extracted_text(c) for c in row) for row in item.rows
            )
            if not any(norm_headers) and not any(any(r) for r in norm_rows):
                continue
            norm_caption = normalize_extracted_text(item.caption or "") or None
            _append_block(
                TableBlock(
                    block_id=_next_block_id(),
                    block_type="table",
                    block_order=order_idx,
                    heading_hierarchy=hierarchy,
                    source_location=item.source_location,
                    original_text=norm_text,
                    headers=norm_headers,
                    rows=norm_rows,
                    caption=norm_caption,
                    complex_structure_flag=item.complex_structure_flag,
                    structural_metadata=dict(item.structural_metadata),
                ),
                norm_text,
            )
            continue

        if item.kind in ("warning", "note"):
            _append_block(
                WarningBlock(
                    block_id=_next_block_id(),
                    block_type=item.kind,
                    block_order=order_idx,
                    heading_hierarchy=hierarchy,
                    source_location=item.source_location,
                    original_text=norm_text,
                    severity_hint=item.severity_hint,
                    structural_metadata=dict(item.structural_metadata),
                ),
                norm_text,
            )
            continue

        if item.kind in ("reference", "footnote"):
            _append_block(
                ReferenceBlock(
                    block_id=_next_block_id(),
                    block_type=item.kind,
                    block_order=order_idx,
                    heading_hierarchy=hierarchy,
                    source_location=item.source_location,
                    original_text=norm_text,
                    citation_index=item.citation_index,
                    structural_metadata=dict(item.structural_metadata),
                ),
                norm_text,
            )
            continue

        # Paragraph (upgrade explicit emergency/contraindication cautions ONLY when caller tagged or plain paragraph)
        _append_block(
            ParagraphBlock(
                block_id=_next_block_id(),
                block_type="paragraph",
                block_order=order_idx,
                heading_hierarchy=hierarchy,
                source_location=item.source_location,
                original_text=norm_text,
                structural_metadata=dict(item.structural_metadata),
            ),
            norm_text,
        )

    return tuple(blocks)


def compute_block_statistics(
    blocks: Sequence[StructuredContentBlock],
    *,
    raw_file_size_bytes: int,
    page_count: int | None = None,
    duration_seconds: float = 0.0,
    warning_count_meta: int = 0,
) -> dict[str, int | float | None]:
    """Compute technical extraction block, word, and character counts."""
    total_chars = 0
    total_words = 0
    headings = 0
    paragraphs = 0
    lists = 0
    tables = 0
    warnings = 0
    references = 0
    footnotes = 0

    for blk in blocks:
        total_chars += len(blk.original_text)
        total_words += len(blk.original_text.split())
        if blk.block_type in ("title", "heading"):
            headings += 1
        elif blk.block_type == "paragraph":
            paragraphs += 1
        elif blk.block_type in ("ordered_list", "unordered_list"):
            lists += 1
        elif blk.block_type == "table":
            tables += 1
        elif blk.block_type in ("warning", "note"):
            warnings += 1
        elif blk.block_type == "reference":
            references += 1
        elif blk.block_type == "footnote":
            footnotes += 1

    return {
        "raw_file_size_bytes": raw_file_size_bytes,
        "extracted_char_count": total_chars,
        "extracted_word_count": total_words,
        "heading_count": headings,
        "paragraph_count": paragraphs,
        "list_count": lists,
        "table_count": tables,
        "warning_count": warnings,
        "reference_count": references,
        "footnote_count": footnotes,
        "content_block_count": len(blocks),
        "page_count": page_count,
        "extraction_duration_seconds": round(duration_seconds, 4),
        "extraction_warning_count": warning_count_meta,
    }
