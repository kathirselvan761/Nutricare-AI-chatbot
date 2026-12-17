"""
NutriCare AI - Section-Aware, Structure-Preserving Medical Chunker.

Segments coherent MedicalSections into deterministic, provenance-tagged chunks
without splitting numbers from units, negations from recommendations, warnings from
related advice, table headers from rows, or introductory statements from lists.

Never truncates oversized indivisible content silently; marks such chunks
REVIEW_REQUIRED for STEP 12.8 tokenizer inspection.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass

from chatbot.rag.chunking_config import ChunkingConfig
from chatbot.rag.chunking_schemas import (
    CleanedContentBlock,
    CleaningResult,
    MedicalSection,
    MedicalTextChunk,
    OverlapMetadata,
)
from chatbot.rag.source_schemas import MedicalDocumentMetadata
from chatbot.rag.token_estimator import (
    estimate_tokens,
    format_heading_context_prefix,
)


# Sentence boundary matcher protecting decimals (7.0) and abbreviations (Dr., U.S., e.g., i.e.)
_ABBREV_PROTECTIONS = (
    ("Dr.", "Dr<DOT>"),
    ("Mr.", "Mr<DOT>"),
    ("Mrs.", "Mrs<DOT>"),
    ("Ms.", "Ms<DOT>"),
    ("U.S.", "U<DOT>S<DOT>"),
    ("U.K.", "U<DOT>K<DOT>"),
    ("e.g.", "e<DOT>g<DOT>"),
    ("i.e.", "i<DOT>e<DOT>"),
    ("et al.", "et al<DOT>"),
    ("vs.", "vs<DOT>"),
    ("approx.", "approx<DOT>"),
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\u0b80-\u0bff(\[\"<≤≥])")


class MedicalChunkingError(RuntimeError):
    """Raised when document chunking violates resource bounds or safety rules."""


@dataclass(frozen=True, slots=True)
class _AtomicUnit:
    """Indivisible or table/list-aware segmentation unit inside a single section."""

    block_ids: tuple[str, ...]
    source_locations: tuple[str, ...]
    text: str
    kind: str  # "prose" | "list" | "table" | "warning" | "reference" | "heading"
    list_intro: str | None = None
    list_items: tuple[str, ...] = ()
    table_caption: str | None = None
    table_headers: tuple[str, ...] = ()
    table_rows: tuple[tuple[str, ...], ...] = ()


def _split_protected_sentences(text: str) -> list[str]:
    """Split English/Unicode paragraphs at safe sentence bounds while keeping decimals & abbreviations intact."""
    sentinel = text
    # Protect numeric decimals e.g. 7.0 -> 7<DOT>0
    sentinel = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", sentinel)
    for orig, repl in _ABBREV_PROTECTIONS:
        sentinel = sentinel.replace(orig, repl)
    parts = [p.replace("<DOT>", ".").strip() for p in _SENTENCE_SPLIT_RE.split(sentinel) if p.strip()]
    return parts or [text.strip()]


def _format_chunk_text(heading_prefix: str, body: str) -> str:
    clean_body = body.strip()
    if heading_prefix:
        return f"{heading_prefix}\n{clean_body}".strip()
    return clean_body


def _chunk_text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _deterministic_chunk_id(
    source_id: str,
    extracted_sha256: str,
    section_id: str,
    block_ids: tuple[str, ...],
    chunk_index: int,
    cleaning_version: str,
    chunking_version: str,
    chunk_text_sha256: str,
) -> str:
    seed = "|".join((
        source_id,
        extracted_sha256,
        section_id,
        ",".join(block_ids),
        str(chunk_index),
        cleaning_version,
        chunking_version,
        chunk_text_sha256,
    ))
    digest8 = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]
    return f"{source_id}_chk_{chunk_index:04d}_{digest8}"


def _build_section_atomic_units(section: MedicalSection) -> list[_AtomicUnit]:
    """
    Pair introductory paragraphs ending in ':' with following lists, skip empty
    structural-only heading repetition (already carried in heading_prefix while
    preserving original block_ids), and keep tables/warnings cohesive.
    """
    blocks = section.blocks
    units: list[_AtomicUnit] = []
    heading_only_ids: list[str] = []
    heading_only_locs: list[str] = []

    i = 0
    n = len(blocks)
    while i < n:
        blk = blocks[i]
        if blk.block_type in ("title", "heading"):
            heading_only_ids.append(blk.block_id)
            heading_only_locs.append(blk.source_location)
            i += 1
            continue

        # Bind introductory lead-in paragraph ending in ':' cleanly with its immediate list
        if (
            blk.block_type == "paragraph"
            and blk.cleaned_text.rstrip().endswith(":")
            and i + 1 < n
            and blocks[i + 1].block_type in ("ordered_list", "unordered_list")
        ):
            nxt = blocks[i + 1]
            bullet_lines = [
                f"- {item}" if nxt.block_type == "unordered_list" else f"{idx + 1}. {item}"
                for idx, item in enumerate(nxt.cleaned_items or (nxt.cleaned_text,))
            ]
            combined = f"{blk.cleaned_text}\n" + "\n".join(bullet_lines)
            units.append(
                _AtomicUnit(
                    block_ids=tuple((*heading_only_ids, blk.block_id, nxt.block_id)),
                    source_locations=tuple((*heading_only_locs, blk.source_location, nxt.source_location)),
                    text=combined,
                    kind="list",
                    list_intro=blk.cleaned_text,
                    list_items=tuple(bullet_lines),
                )
            )
            heading_only_ids.clear()
            heading_only_locs.clear()
            i += 2
            continue

        if blk.block_type in ("ordered_list", "unordered_list"):
            bullet_lines = [
                f"- {item}" if blk.block_type == "unordered_list" else f"{idx + 1}. {item}"
                for idx, item in enumerate(blk.cleaned_items or (blk.cleaned_text,))
            ]
            units.append(
                _AtomicUnit(
                    block_ids=tuple((*heading_only_ids, blk.block_id)),
                    source_locations=tuple((*heading_only_locs, blk.source_location)),
                    text="\n".join(bullet_lines),
                    kind="list",
                    list_items=tuple(bullet_lines),
                )
            )
            heading_only_ids.clear()
            heading_only_locs.clear()
            i += 1
            continue

        if blk.block_type == "table":
            units.append(
                _AtomicUnit(
                    block_ids=tuple((*heading_only_ids, blk.block_id)),
                    source_locations=tuple((*heading_only_locs, blk.source_location)),
                    text=blk.cleaned_text,
                    kind="table",
                    table_caption=blk.caption,
                    table_headers=blk.cleaned_headers,
                    table_rows=blk.cleaned_rows,
                )
            )
            heading_only_ids.clear()
            heading_only_locs.clear()
            i += 1
            continue

        kind = (
            "warning"
            if blk.block_type in ("warning", "note")
            else "reference"
            if blk.block_type in ("reference", "footnote")
            else "prose"
        )
        units.append(
            _AtomicUnit(
                block_ids=tuple((*heading_only_ids, blk.block_id)),
                source_locations=tuple((*heading_only_locs, blk.source_location)),
                text=blk.cleaned_text,
                kind=kind,
            )
        )
        heading_only_ids.clear()
        heading_only_locs.clear()
        i += 1

    if heading_only_ids:
        if units:
            last = units[-1]
            units[-1] = _AtomicUnit(
                block_ids=last.block_ids + tuple(heading_only_ids),
                source_locations=last.source_locations + tuple(heading_only_locs),
                text=last.text,
                kind=last.kind,
                list_intro=last.list_intro,
                list_items=last.list_items,
                table_caption=last.table_caption,
                table_headers=last.table_headers,
                table_rows=last.table_rows,
            )
        else:
            # Section consists only of heading(s) cleanly represented as heading text
            heading_txt = " | ".join(
                b.cleaned_text for b in blocks if b.block_id in heading_only_ids
            )
            units.append(
                _AtomicUnit(
                    block_ids=tuple(heading_only_ids),
                    source_locations=tuple(heading_only_locs),
                    text=heading_txt,
                    kind="heading",
                )
            )

    return units


def _segment_long_list(
    unit: _AtomicUnit,
    heading_prefix: str,
    config: ChunkingConfig,
) -> list[tuple[str, bool]]:
    """Segment an oversized list at whole-item boundaries preserving list_intro on each part."""
    parts: list[tuple[str, bool]] = []
    cur_lines: list[str] = []
    prefix_intro = f"{unit.list_intro}\n" if unit.list_intro else ""

    for item_line in unit.list_items:
        candidate_lines = [*cur_lines, item_line]
        candidate_body = f"{prefix_intro}" + "\n".join(candidate_lines)
        toks = estimate_tokens(_format_chunk_text(heading_prefix, candidate_body)).estimated_token_count
        if toks <= config.max_chunk_tokens:
            cur_lines = candidate_lines
            continue

        if cur_lines:
            body_flush = f"{prefix_intro}" + "\n".join(cur_lines)
            flush_toks = estimate_tokens(_format_chunk_text(heading_prefix, body_flush)).estimated_token_count
            parts.append((body_flush, flush_toks > config.max_chunk_tokens))
            cur_lines = [item_line]
        else:
            # Single item + heading/intro alone exceeds max_chunk_tokens -> indivisible, mark REVIEW_REQUIRED
            single_body = f"{prefix_intro}{item_line}"
            parts.append((single_body, True))
            cur_lines = []

    if cur_lines:
        body_tail = f"{prefix_intro}" + "\n".join(cur_lines)
        tail_toks = estimate_tokens(_format_chunk_text(heading_prefix, body_tail)).estimated_token_count
        parts.append((body_tail, tail_toks > config.max_chunk_tokens))

    return parts


def _segment_long_table(
    unit: _AtomicUnit,
    heading_prefix: str,
    config: ChunkingConfig,
) -> list[tuple[str, bool]]:
    """Segment an oversized table strictly at row boundaries repeating caption + headers."""
    header_lines: list[str] = []
    if unit.table_caption:
        header_lines.append(f"Table: {unit.table_caption}")
    if unit.table_headers:
        header_lines.append(" | ".join(unit.table_headers))
    header_prefix = "\n".join(header_lines)

    if not unit.table_rows:
        toks = estimate_tokens(_format_chunk_text(heading_prefix, unit.text)).estimated_token_count
        return [(unit.text, toks > config.max_chunk_tokens)]

    parts: list[tuple[str, bool]] = []
    cur_rows: list[str] = []
    for row in unit.table_rows:
        row_str = " | ".join(row)
        candidate_rows = [*cur_rows, row_str]
        body = (f"{header_prefix}\n" if header_prefix else "") + "\n".join(candidate_rows)
        toks = estimate_tokens(_format_chunk_text(heading_prefix, body)).estimated_token_count
        if toks <= config.max_chunk_tokens:
            cur_rows = candidate_rows
            continue

        if cur_rows:
            flush_body = (f"{header_prefix}\n" if header_prefix else "") + "\n".join(cur_rows)
            flush_toks = estimate_tokens(_format_chunk_text(heading_prefix, flush_body)).estimated_token_count
            parts.append((flush_body, flush_toks > config.max_chunk_tokens))
            cur_rows = [row_str]
        else:
            single_row_body = (f"{header_prefix}\n" if header_prefix else "") + row_str
            parts.append((single_row_body, True))
            cur_rows = []

    if cur_rows:
        tail_body = (f"{header_prefix}\n" if header_prefix else "") + "\n".join(cur_rows)
        tail_toks = estimate_tokens(_format_chunk_text(heading_prefix, tail_body)).estimated_token_count
        parts.append((tail_body, tail_toks > config.max_chunk_tokens))

    return parts


def _segment_long_prose(
    text: str,
    heading_prefix: str,
    config: ChunkingConfig,
) -> list[tuple[str, bool, str | None]]:
    """
    Split an oversized paragraph strictly on sentence boundaries with intra-paragraph
    sentence overlap up to target_overlap_tokens. Returns `(body, oversized_flag, overlap_text)`.
    """
    sentences = _split_protected_sentences(text)
    segments: list[tuple[str, bool, str | None]] = []
    cur_sents: list[str] = []
    prev_tail_overlap: str | None = None

    for sent in sentences:
        prefix_overlap = f"{prev_tail_overlap} " if prev_tail_overlap and not cur_sents else ""
        candidate_body = f"{prefix_overlap}" + " ".join([*cur_sents, sent])
        toks = estimate_tokens(_format_chunk_text(heading_prefix, candidate_body)).estimated_token_count
        if toks <= config.target_chunk_tokens_max or (not cur_sents and toks <= config.max_chunk_tokens):
            if not cur_sents and prev_tail_overlap:
                cur_sents = [sent]
            else:
                cur_sents.append(sent)
            continue

        if cur_sents:
            flush_prefix = f"{prev_tail_overlap} " if prev_tail_overlap else ""
            flush_body = (flush_prefix + " ".join(cur_sents)).strip()
            flush_toks = estimate_tokens(_format_chunk_text(heading_prefix, flush_body)).estimated_token_count
            segments.append((flush_body, flush_toks > config.max_chunk_tokens, prev_tail_overlap))

            # Select trailing sentence overlap <= target_overlap_tokens from cur_sents
            cand_overlap = cur_sents[-1]
            if estimate_tokens(cand_overlap).estimated_token_count <= config.target_overlap_tokens:
                prev_tail_overlap = cand_overlap
            else:
                prev_tail_overlap = None

            # Verify new sentence + overlap fits max_chunk_tokens cleanly
            test_with_overlap = f"{prev_tail_overlap} {sent}".strip() if prev_tail_overlap else sent
            if estimate_tokens(_format_chunk_text(heading_prefix, test_with_overlap)).estimated_token_count > config.max_chunk_tokens:
                prev_tail_overlap = None
            cur_sents = [sent]
        else:
            # Single sentence exceeds max_chunk_tokens -> keep indivisible rather than unsafe chop
            segments.append((sent, True, prev_tail_overlap))
            prev_tail_overlap = None
            cur_sents = []

    if cur_sents:
        tail_prefix = f"{prev_tail_overlap} " if prev_tail_overlap else ""
        tail_body = (tail_prefix + " ".join(cur_sents)).strip()
        tail_toks = estimate_tokens(_format_chunk_text(heading_prefix, tail_body)).estimated_token_count
        segments.append((tail_body, tail_toks > config.max_chunk_tokens, prev_tail_overlap))

    return segments


def chunk_document_sections(
    *,
    cleaning_result: CleaningResult,
    sections: Sequence[MedicalSection],
    registry_doc: MedicalDocumentMetadata,
    license_reference: str | None,
    attribution_requirements: str | None,
    usage_restrictions: tuple[str, ...],
    refresh_requirements: str | None,
    config: ChunkingConfig | None = None,
) -> tuple[MedicalTextChunk, ...]:
    """
    Create deterministic, provenance-tagged, section-aware candidate chunks
    across all MedicalSections of one validated document.
    """
    cfg = config if config is not None else ChunkingConfig()
    chunks: list[MedicalTextChunk] = []
    chunk_index = 0

    for section in sections:
        if section.source_id != registry_doc.source_id:
            raise MedicalChunkingError(
                f"Cross-document merge attempt refused: {section.source_id} != {registry_doc.source_id}"
            )

        heading_prefix = format_heading_context_prefix(section.heading_path)
        section_warnings = tuple(
            b.cleaned_text
            for b in section.blocks
            if b.block_type in ("warning", "note") and len(b.cleaned_text) <= 400
        )

        units = _build_section_atomic_units(section)
        # Buffer consecutive compatible prose/warning units inside same section up to target_chunk_tokens_max
        cur_text_parts: list[str] = []
        cur_block_ids: list[str] = []
        cur_locs: list[str] = []
        last_chunk_id_in_section: str | None = None
        last_sentence_in_section: str | None = None

        def _emit_chunk(
            body_text: str,
            b_ids: tuple[str, ...],
            s_locs: tuple[str, ...],
            *,
            oversized: bool = False,
            overlap_text: str | None = None,
            overlap_src_id: str | None = None,
        ) -> str:
            nonlocal chunk_index
            if chunk_index >= cfg.max_chunks_per_document:
                raise MedicalChunkingError(
                    f"Chunk count exceeds max_chunks_per_document ({cfg.max_chunks_per_document}); "
                    "silent truncation prohibited."
                )

            full_text = _format_chunk_text(heading_prefix, body_text)
            tok_res = estimate_tokens(full_text, estimator_version=cfg.token_estimator_version)
            is_over = oversized or (tok_res.estimated_token_count > cfg.max_chunk_tokens)
            q_status = (
                "REVIEW_REQUIRED"
                if is_over or section.ambiguous_relationship
                else "PASS"
            )
            c_sha = _chunk_text_sha256(full_text)
            cid = _deterministic_chunk_id(
                registry_doc.source_id,
                cleaning_result.extracted_document_sha256,
                section.section_id,
                b_ids,
                chunk_index,
                cleaning_result.cleaning_version,
                cfg.chunking_version,
                c_sha,
            )

            ov_meta = OverlapMetadata(
                has_leading_overlap=bool(overlap_text and overlap_src_id),
                overlap_source_chunk_id=overlap_src_id if overlap_text else None,
                overlap_estimated_tokens=(
                    estimate_tokens(overlap_text, estimator_version=cfg.token_estimator_version).estimated_token_count
                    if overlap_text
                    else 0
                ),
                overlap_preview=overlap_text[:140] if overlap_text else None,
            )

            review_status = (
                "IN_REVIEW" if registry_doc.clinical_review_status == "IN_REVIEW" else "PENDING"
            )

            chunks.append(
                MedicalTextChunk(
                    chunk_id=cid,
                    source_id=registry_doc.source_id,
                    organization_id=registry_doc.organization_id,
                    document_title=registry_doc.document_title,
                    source_url=registry_doc.source_url,
                    official_document_url=registry_doc.official_document_url,
                    document_version=registry_doc.document_version,
                    publication_date=registry_doc.publication_date,
                    last_updated_date=registry_doc.last_updated_date,
                    language=registry_doc.language,
                    medical_domains=registry_doc.medical_domains,
                    target_audience=registry_doc.target_audience,
                    geographic_scope=registry_doc.geographic_scope,
                    section_id=section.section_id,
                    heading_path=section.heading_path,
                    chunk_index=chunk_index,
                    original_block_ids=tuple(dict.fromkeys(b_ids)),
                    original_source_locations=tuple(dict.fromkeys(s_locs)),
                    chunk_text=full_text,
                    character_count=tok_res.text_char_count,
                    word_count=tok_res.word_count,
                    estimated_token_count=tok_res.estimated_token_count,
                    token_count_method=f"{tok_res.estimation_method} ({tok_res.estimator_version})",
                    overlap_metadata=ov_meta,
                    warning_context=section_warnings,
                    license_status=registry_doc.license_status,
                    license_reference=license_reference,
                    attribution_requirements=attribution_requirements,
                    usage_restrictions=usage_restrictions,
                    refresh_requirements=refresh_requirements,
                    raw_file_sha256=cleaning_result.raw_file_sha256,
                    extracted_document_sha256=cleaning_result.extracted_document_sha256,
                    chunk_sha256=c_sha,
                    cleaning_version=cleaning_result.cleaning_version,
                    chunking_version=cfg.chunking_version,
                    quality_status=q_status,
                    clinical_review_status=review_status,
                    ingestion_allowed=False,
                    patient_facing_allowed=False,
                    clinical_use_allowed=False,
                )
            )
            chunk_index += 1
            return cid

        def _flush_prose_buffer() -> None:
            nonlocal last_chunk_id_in_section, last_sentence_in_section
            if not cur_text_parts:
                return
            joined_body = "\n\n".join(cur_text_parts)
            # Only apply trailing overlap from previous prose chunk in this SAME section if budget fits
            ov_text: str | None = None
            ov_src: str | None = None
            if (
                last_chunk_id_in_section
                and last_sentence_in_section
                and estimate_tokens(last_sentence_in_section).estimated_token_count <= cfg.target_overlap_tokens
            ):
                candidate_with_ov = f"{last_sentence_in_section}\n\n{joined_body}"
                if estimate_tokens(_format_chunk_text(heading_prefix, candidate_with_ov)).estimated_token_count <= cfg.max_chunk_tokens:
                    joined_body = candidate_with_ov
                    ov_text = last_sentence_in_section
                    ov_src = last_chunk_id_in_section

            emitted_id = _emit_chunk(
                joined_body,
                tuple(cur_block_ids),
                tuple(cur_locs),
                overlap_text=ov_text,
                overlap_src_id=ov_src,
            )
            sents = _split_protected_sentences(cur_text_parts[-1])
            last_sentence_in_section = sents[-1] if sents else None
            last_chunk_id_in_section = emitted_id
            cur_text_parts.clear()
            cur_block_ids.clear()
            cur_locs.clear()

        for unit in units:
            unit_full_tokens = estimate_tokens(
                _format_chunk_text(heading_prefix, unit.text),
                estimator_version=cfg.token_estimator_version,
            ).estimated_token_count

            # Check if appending this unit to active buffer fits comfortably within target_chunk_tokens_max / max_chunk_tokens
            if cur_text_parts:
                candidate_joined = "\n\n".join([*cur_text_parts, unit.text])
                cand_tokens = estimate_tokens(
                    _format_chunk_text(heading_prefix, candidate_joined),
                    estimator_version=cfg.token_estimator_version,
                ).estimated_token_count
                if cand_tokens <= cfg.max_chunk_tokens and (
                    cand_tokens <= cfg.target_chunk_tokens_max or unit_full_tokens <= 45
                ):
                    cur_text_parts.append(unit.text)
                    cur_block_ids.extend(unit.block_ids)
                    cur_locs.extend(unit.source_locations)
                    continue
                _flush_prose_buffer()

            # Now cur_text_parts is empty; check whether unit itself fits <= max_chunk_tokens
            if unit_full_tokens <= cfg.max_chunk_tokens:
                cur_text_parts.append(unit.text)
                cur_block_ids.extend(unit.block_ids)
                cur_locs.extend(unit.source_locations)
                continue

            # Unit > max_chunk_tokens: segment cleanly without silent truncation
            if unit.kind == "table":
                for tbody, tover in _segment_long_table(unit, heading_prefix, cfg):
                    last_chunk_id_in_section = _emit_chunk(
                        tbody, unit.block_ids, unit.source_locations, oversized=tover
                    )
                    last_sentence_in_section = None
            elif unit.kind == "list":
                for lbody, lover in _segment_long_list(unit, heading_prefix, cfg):
                    last_chunk_id_in_section = _emit_chunk(
                        lbody, unit.block_ids, unit.source_locations, oversized=lover
                    )
                    last_sentence_in_section = None
            elif unit.kind == "warning":
                # Keep warning/caution intact rather than chopping mid-warning
                last_chunk_id_in_section = _emit_chunk(
                    unit.text, unit.block_ids, unit.source_locations, oversized=True
                )
                last_sentence_in_section = None
            else:
                for pbody, pover, pov in _segment_long_prose(unit.text, heading_prefix, cfg):
                    prev_id = last_chunk_id_in_section
                    last_chunk_id_in_section = _emit_chunk(
                        pbody,
                        unit.block_ids,
                        unit.source_locations,
                        oversized=pover,
                        overlap_text=pov,
                        overlap_src_id=prev_id if pov else None,
                    )
                    sents = _split_protected_sentences(pbody)
                    last_sentence_in_section = sents[-1] if sents else None

        _flush_prose_buffer()

    return tuple(chunks)
