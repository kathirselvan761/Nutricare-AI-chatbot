"""
NutriCare AI - Medical Section Builder.

Groups cleaned content blocks of a single document into coherent, hierarchical
MedicalSection objects preserving heading hierarchy, paragraph/list/table/warning
associations, and 100% block ID traceability without cross-document merging or
fabricated headings.
"""

from __future__ import annotations

import hashlib

from chatbot.rag.chunking_schemas import CleanedContentBlock, CleaningResult, MedicalSection


class SectionBuilderError(ValueError):
    """Raised when section construction receives empty or inconsistent blocks."""


def _deterministic_section_id(
    source_id: str,
    section_order: int,
    heading_path: tuple[str, ...],
    block_ids: tuple[str, ...],
) -> str:
    payload = "|".join((source_id, str(section_order), *heading_path, *block_ids))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8]
    return f"{source_id}_sec_{section_order:04d}_{digest}"


def build_medical_sections(cleaning_result: CleaningResult) -> tuple[MedicalSection, ...]:
    """
    Build ordered MedicalSection objects cleanly from a single CleaningResult.

    Preserves full heading hierarchy, attaches empty parent heading blocks to
    their child subsection (maintaining 100% block coverage without generating
    empty heading-only sections), keeps warnings bound to the recommendations
    they qualify, and isolates trailing citation/reference lists cleanly.
    """
    blocks = cleaning_result.cleaned_blocks
    if not blocks:
        raise SectionBuilderError(
            f"Cannot build sections for '{cleaning_result.source_id}' with empty blocks."
        )

    source_id = cleaning_result.source_id
    doc_title = cleaning_result.document_title
    sections: list[MedicalSection] = []

    heading_stack: list[tuple[int, str]] = [(1, doc_title)]
    # Buffer for current active section
    active_blocks: list[CleanedContentBlock] = []
    # Pending title / empty-parent headings accumulated before next body block
    pending_heading_blocks: list[CleanedContentBlock] = []
    trailing_ref_blocks: list[CleanedContentBlock] = []
    seen_any_heading_beyond_title = False
    ambiguous_preamble = False

    def _current_paths() -> tuple[str | None, str | None, tuple[str, ...]]:
        path = tuple(text for _, text in heading_stack) or (doc_title,)
        if len(path) >= 3:
            return path[-2], path[-1], path
        if len(path) == 2:
            return path[0], path[1], path
        return None, path[0], path

    def _flush_active(
        parent_h: str | None,
        sec_h: str | None,
        h_path: tuple[str, ...],
    ) -> None:
        if not active_blocks:
            return
        all_blocks = tuple(active_blocks)
        block_ids = tuple(b.block_id for b in all_blocks)
        warn_ids = tuple(b.block_id for b in all_blocks if b.block_type in ("warning", "note"))
        fn_ids = tuple(b.block_id for b in all_blocks if b.block_type in ("reference", "footnote"))
        has_table = any(b.block_type == "table" for b in all_blocks)
        has_warning = len(warn_ids) > 0
        notes: list[str] = []
        has_non_heading_content = any(
            b.block_type not in ("title", "heading") for b in all_blocks
        )
        ambiguous = False
        if not seen_any_heading_beyond_title and has_non_heading_content:
            # Summary-only documents without H2/H3 subsections stay anchored to title cleanly
            notes.append("Document uses title-level section without nested subheadings.")
        if ambiguous_preamble and len(sections) == 0 and has_warning:
            ambiguous = True
            notes.append(
                "Opening warning/note precedes body headings; confirm scope during review."
            )

        sec_idx = len(sections)
        sections.append(
            MedicalSection(
                section_id=_deterministic_section_id(source_id, sec_idx, h_path, block_ids),
                source_id=source_id,
                section_order=sec_idx,
                document_title=doc_title,
                parent_heading=parent_h,
                section_heading=sec_h,
                heading_path=h_path,
                block_ids=block_ids,
                blocks=all_blocks,
                warning_block_ids=warn_ids,
                footnote_block_ids=fn_ids,
                has_table=has_table,
                has_warning=has_warning,
                ambiguous_relationship=ambiguous,
                review_notes=tuple(notes),
            )
        )
        active_blocks.clear()

    active_parent, active_heading, active_path = _current_paths()

    for idx, blk in enumerate(blocks):
        if blk.block_type == "title":
            heading_stack = [(1, blk.cleaned_text or doc_title)]
            pending_heading_blocks.append(blk)
            active_parent, active_heading, active_path = _current_paths()
            continue

        if blk.block_type == "heading":
            # Flush only if current active section already contains real body content
            if any(b.block_type not in ("title", "heading") for b in active_blocks):
                _flush_active(active_parent, active_heading, active_path)

            seen_any_heading_beyond_title = True
            level = blk.heading_level if blk.heading_level is not None else 2
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            if not heading_stack:
                heading_stack = [(1, doc_title)]
            heading_stack.append((level, blk.cleaned_text))
            active_parent, active_heading, active_path = _current_paths()
            pending_heading_blocks.append(blk)
            continue

        if blk.block_type in ("reference", "footnote") and idx >= len(blocks) - 20:
            # Check if trailing blocks are only references/notes at the bottom
            trailing_only_refs_or_notes = all(
                later.block_type in ("reference", "footnote", "note")
                for later in blocks[idx:]
            )
            if trailing_only_refs_or_notes and blk.block_type == "reference":
                trailing_ref_blocks.append(blk)
                continue

        if not active_blocks and pending_heading_blocks:
            active_blocks.extend(pending_heading_blocks)
            pending_heading_blocks.clear()

        if not seen_any_heading_beyond_title and blk.block_type == "warning" and len(active_blocks) <= 1:
            ambiguous_preamble = True

        active_blocks.append(blk)

    # Flush trailing body section (attaching any leftover empty trailing heading safely if needed)
    if pending_heading_blocks and active_blocks:
        active_blocks.extend(pending_heading_blocks)
        pending_heading_blocks.clear()
    elif pending_heading_blocks and not active_blocks:
        active_blocks.extend(pending_heading_blocks)
        pending_heading_blocks.clear()

    _flush_active(active_parent, active_heading, active_path)

    if trailing_ref_blocks:
        ref_blocks_tup = tuple(trailing_ref_blocks)
        ref_ids = tuple(b.block_id for b in ref_blocks_tup)
        ref_path = (doc_title, "References")
        sec_idx = len(sections)
        sections.append(
            MedicalSection(
                section_id=_deterministic_section_id(source_id, sec_idx, ref_path, ref_ids),
                source_id=source_id,
                section_order=sec_idx,
                document_title=doc_title,
                parent_heading=doc_title,
                section_heading="References",
                heading_path=ref_path,
                block_ids=ref_ids,
                blocks=ref_blocks_tup,
                warning_block_ids=(),
                footnote_block_ids=ref_ids,
                has_table=False,
                has_warning=False,
                ambiguous_relationship=False,
                review_notes=("Source bibliography/references grouped at document end.",),
            )
        )

    return tuple(sections)
