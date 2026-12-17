"""
NutriCare AI - Candidate Medical Chunk Quality Validator.

Verifies chunk integrity, unique deterministic IDs, exact source hash & block
provenance traceability, numerical/negation/warning/table/list preservation,
source-content coverage, permission inheritance, freshness enforcement, and
clinical/production ingestion restrictions.
"""

from __future__ import annotations

import hashlib
import hmac
import re
from collections import Counter

from chatbot.rag.chunking_config import ChunkingConfig
from chatbot.rag.chunking_schemas import (
    ChunkPermissionMetadata,
    ChunkQualityResult,
    ChunkQualityStatus,
    ChunkSourceProvenance,
    CleaningResult,
    MedicalTextChunk,
)
from chatbot.rag.extraction_schemas import (
    ExtractedDocument,
    ListBlock,
    TableBlock,
)
from chatbot.rag.medical_text_validator import (
    _INEQUALITY_RE,
    _NEGATION_RE,
    _NUMERIC_TOKEN_RE,
)


def _norm_tokens(pattern: re.Pattern[str], text: str) -> Counter[str]:
    return Counter(re.sub(r"\s+", " ", m.group(0)).strip().lower() for m in pattern.finditer(text))


def validate_document_chunks(
    *,
    extracted_doc: ExtractedDocument,
    cleaning_result: CleaningResult,
    chunks: tuple[MedicalTextChunk, ...],
    provenance: ChunkSourceProvenance,
    permissions: ChunkPermissionMetadata,
    config: ChunkingConfig | None = None,
) -> ChunkQualityResult:
    """
    Validate all generated candidate chunks for one document fail-closed.

    Technical PASS indicates structural, coverage, and provenance checks succeeded
    under provisional token limits and NEVER implies clinical approval.
    """
    cfg = config if config is not None else ChunkingConfig()
    failure_reasons: list[str] = []
    warnings: list[str] = list(cleaning_result.cleaning_warnings)

    if (
        not permissions.cleaning_permitted
        or not permissions.chunking_permitted
        or permissions.freshness_status == "STALE"
    ):
        orig_cnt = len(extracted_doc.content_blocks)
        return ChunkQualityResult(
            source_id=extracted_doc.source_id,
            quality_status="BLOCKED",
            checks=(("permission_and_freshness", False),),
            warnings=tuple(dict.fromkeys(warnings)),
            failure_reasons=(
                f"Chunking blocked by permission or freshness gate (freshness={permissions.freshness_status}).",
            ),
            total_chunks=0,
            unique_chunks=0,
            duplicate_chunks=0,
            oversized_chunks=0,
            original_block_count=orig_cnt,
            covered_block_count=0,
            excluded_block_ids=tuple(b.block_id for b in extracted_doc.content_blocks),
            source_coverage_ratio=0.0,
            is_technically_valid=False,
            clinical_approval_granted=False,
            ingestion_allowed=False,
            patient_facing_allowed=False,
        )

    nonempty_ok = bool(chunks) and all(
        bool(c.chunk_text.strip()) and c.character_count > 0 and c.word_count > 0 and c.estimated_token_count > 0
        for c in chunks
    )
    if not nonempty_ok:
        failure_reasons.append("Document produced zero chunks or empty chunk text.")

    seen_ids: set[str] = set()
    unique_ids_ok = True
    sha_ok = True
    prov_ok = True
    valid_refs_ok = True
    safety_ok = True
    inheritance_ok = True
    overlap_ok = True
    oversized_count = 0

    all_orig_ids = [b.block_id for b in extracted_doc.content_blocks]
    orig_id_set = set(all_orig_ids)
    covered_ids: set[str] = set()

    chunks_by_id: dict[str, MedicalTextChunk] = {}
    section_hash_seen: set[tuple[str, str]] = set()
    duplicate_chunks_in_same_section = 0
    unique_sha_set: set[str] = set()

    for idx, ch in enumerate(chunks):
        if ch.chunk_id in seen_ids or ch.chunk_index != idx:
            unique_ids_ok = False
            failure_reasons.append(f"Duplicate chunk_id or invalid chunk_index at {idx}.")
        seen_ids.add(ch.chunk_id)
        chunks_by_id[ch.chunk_id] = ch
        unique_sha_set.add(ch.chunk_sha256)

        if (ch.section_id, ch.chunk_sha256) in section_hash_seen:
            duplicate_chunks_in_same_section += 1
        section_hash_seen.add((ch.section_id, ch.chunk_sha256))

        actual_sha = hashlib.sha256(ch.chunk_text.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(actual_sha, ch.chunk_sha256):
            sha_ok = False
            failure_reasons.append(f"chunk_sha256 mismatch for {ch.chunk_id}.")

        if (
            ch.source_id != provenance.source_id
            or not hmac.compare_digest(ch.raw_file_sha256, provenance.raw_file_sha256)
            or not hmac.compare_digest(ch.extracted_document_sha256, provenance.extracted_document_sha256)
        ):
            prov_ok = False
            failure_reasons.append(f"Source provenance/hash mismatch on chunk {ch.chunk_id}.")

        for bid in ch.original_block_ids:
            if bid not in orig_id_set:
                valid_refs_ok = False
                failure_reasons.append(f"Unknown block_id '{bid}' referenced in chunk {ch.chunk_id}.")
            else:
                covered_ids.add(bid)

        if (
            ch.clinical_review_status == "APPROVED"
            or ch.ingestion_allowed is not False
            or ch.patient_facing_allowed is not False
            or ch.clinical_use_allowed is not False
        ):
            safety_ok = False
            failure_reasons.append(f"Unsafe approval/ingestion flag on chunk {ch.chunk_id}.")

        if (
            ch.license_status != permissions.license_status
            or ch.license_reference != permissions.license_reference
            or ch.attribution_requirements != permissions.attribution_requirements
            or set(permissions.usage_restrictions) - set(ch.usage_restrictions)
            or ch.refresh_requirements != permissions.refresh_requirements
        ):
            inheritance_ok = False
            failure_reasons.append(f"Permission/attribution inheritance mismatch on {ch.chunk_id}.")

        if ch.overlap_metadata.has_leading_overlap:
            src_cid = ch.overlap_metadata.overlap_source_chunk_id
            if not src_cid or src_cid not in chunks_by_id or chunks_by_id[src_cid].section_id != ch.section_id:
                overlap_ok = False
                failure_reasons.append(f"Invalid cross-section or dangling overlap source on {ch.chunk_id}.")

        if ch.estimated_token_count > cfg.max_chunk_tokens:
            oversized_count += 1
            warnings.append(
                f"Chunk {ch.chunk_id} ({ch.estimated_token_count} est tokens) exceeds max_chunk_tokens ({cfg.max_chunk_tokens}); preserved without silent truncation for review."
            )

    if len(chunks) > cfg.max_chunks_per_document:
        failure_reasons.append(
            f"Chunk count ({len(chunks)}) exceeds max_chunks_per_document ({cfg.max_chunks_per_document})."
        )

    excluded_ids = tuple(bid for bid in all_orig_ids if bid not in covered_ids)
    coverage_ratio = round(len(covered_ids) / len(all_orig_ids), 4) if all_orig_ids else 0.0
    coverage_ok = len(excluded_ids) == 0 and len(all_orig_ids) > 0
    if excluded_ids:
        failure_reasons.append(
            f"Source coverage incomplete: missing original block(s): {', '.join(excluded_ids[:5])}"
        )

    # Verify numeric expressions and medical negations from cleaned body appear intact in chunks,
    # and every heading's cleaned text (which may live in heading_path prefix) is preserved.
    body_blocks_clean = "\n".join(
        b.cleaned_text
        for b in cleaning_result.cleaned_blocks
        if b.block_type not in ("title", "heading")
    )
    chunks_body_all = "\n".join(
        "\n".join(c.chunk_text.splitlines()[1:])
        if c.chunk_text.startswith("[") and "\n" in c.chunk_text
        else c.chunk_text
        for c in chunks
    )

    clean_nums = _norm_tokens(_NUMERIC_TOKEN_RE, body_blocks_clean)
    chunk_nums = _norm_tokens(_NUMERIC_TOKEN_RE, chunks_body_all)
    missing_nums = clean_nums - chunk_nums
    numbers_ok = not bool(missing_nums)
    if missing_nums:
        failure_reasons.append(
            f"Numerical expression(s) lost during chunking: {sorted(missing_nums.keys())[:5]}"
        )

    clean_ineq = _norm_tokens(_INEQUALITY_RE, body_blocks_clean)
    chunk_ineq = _norm_tokens(_INEQUALITY_RE, chunks_body_all)
    if clean_ineq - chunk_ineq:
        numbers_ok = False
        failure_reasons.append("Inequality symbol lost during chunking.")

    clean_negs = _norm_tokens(_NEGATION_RE, body_blocks_clean)
    chunk_negs = _norm_tokens(_NEGATION_RE, chunks_body_all)
    missing_negs = clean_negs - chunk_negs
    negations_ok = not bool(missing_negs)
    if missing_negs:
        failure_reasons.append(
            f"Medical negation(s) lost during chunking: {sorted(missing_negs.keys())[:5]}"
        )

    # Also ensure heading blocks with numbers or negations are faithfully represented in chunk_text/heading_path
    full_chunks_text = "\n".join(c.chunk_text for c in chunks)
    for b in cleaning_result.cleaned_blocks:
        if b.block_type in ("title", "heading") and b.cleaned_text not in full_chunks_text:
            if not any(b.cleaned_text in c.heading_path for c in chunks):
                numbers_ok = False
                negations_ok = False
                failure_reasons.append(
                    f"Heading context '{b.cleaned_text}' omitted from chunks."
                )

    # Warning preservation check
    warnings_ok = True
    for cb in cleaning_result.cleaned_blocks:
        if cb.block_type in ("warning", "note") and cb.block_id not in covered_ids:
            warnings_ok = False
            failure_reasons.append(f"Warning/note block omitted from chunks: {cb.block_id}")

    # Table & List header/item coverage check
    tables_lists_ok = True
    for ob in extracted_doc.content_blocks:
        if isinstance(ob, TableBlock):
            table_chunks = [c for c in chunks if ob.block_id in c.original_block_ids]
            if not table_chunks:
                tables_lists_ok = False
                failure_reasons.append(f"Table block omitted from chunks: {ob.block_id}")
            elif ob.headers:
                first_hdr = ob.headers[0].strip()
                if first_hdr and not all(first_hdr in tc.chunk_text for tc in table_chunks):
                    tables_lists_ok = False
                    failure_reasons.append(f"Table header '{first_hdr}' missing from segmented table chunk.")
        elif isinstance(ob, ListBlock):
            if ob.block_id not in covered_ids:
                tables_lists_ok = False
                failure_reasons.append(f"List block omitted from chunks: {ob.block_id}")

    checks = (
        ("nonempty_chunks_generated", nonempty_ok),
        ("unique_deterministic_chunk_ids", unique_ids_ok),
        ("chunk_sha256_integrity", sha_ok),
        ("source_provenance_consistent", prov_ok),
        ("original_block_references_valid", valid_refs_ok),
        ("source_content_coverage_complete", coverage_ok),
        ("numerical_values_preserved", numbers_ok),
        ("medical_negations_preserved", negations_ok),
        ("warnings_preserved", warnings_ok),
        ("tables_and_lists_preserved", tables_lists_ok),
        ("overlap_constraints_valid", overlap_ok),
        ("license_and_attribution_inherited", inheritance_ok),
        ("clinical_and_ingestion_safety", safety_ok),
    )

    if not all(flag for _, flag in checks):
        status: ChunkQualityStatus = "FAILED"
        is_valid = False
    elif (
        oversized_count > 0
        or cleaning_result.requires_review
        or any(c.quality_status == "REVIEW_REQUIRED" for c in chunks)
        or duplicate_chunks_in_same_section > 0
    ):
        status = "REVIEW_REQUIRED"
        is_valid = True
    else:
        status = "PASS"
        is_valid = True

    return ChunkQualityResult(
        source_id=extracted_doc.source_id,
        quality_status=status,
        checks=checks,
        warnings=tuple(dict.fromkeys(warnings)),
        failure_reasons=tuple(dict.fromkeys(failure_reasons)),
        total_chunks=len(chunks),
        unique_chunks=len(unique_sha_set),
        duplicate_chunks=duplicate_chunks_in_same_section,
        oversized_chunks=oversized_count,
        original_block_count=len(all_orig_ids),
        covered_block_count=len(covered_ids),
        excluded_block_ids=excluded_ids,
        source_coverage_ratio=coverage_ratio,
        is_technically_valid=is_valid,
        clinical_approval_granted=False,
        ingestion_allowed=False,
        patient_facing_allowed=False,
    )
