"""
NutriCare AI - Offline Candidate Medical Text Cleaning & Chunking Pipeline.

Orchestrates registry/manifest loading, permission & freshness gating (including
NHS 7-day currency check), extracted SHA256 verification, exclusion of unresolved
REVIEW_REQUIRED/BLOCKED/FAILED documents, conservative cleaning, preservation
validation, section construction, token estimation, chunking, metadata packaging,
and idempotent atomic candidate-review output persistence.
"""

from __future__ import annotations

import hashlib
import hmac
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chatbot.rag.chunk_metadata import (
    build_chunk_provenance_and_permissions,
    build_document_chunk_metadata_package,
)
from chatbot.rag.chunk_validator import validate_document_chunks
from chatbot.rag.chunking_config import (
    CHUNKING_SCHEMA_VERSION,
    ChunkingConfig,
    resolve_chunk_output_path,
    resolve_chunking_metadata_path,
    resolve_cleaned_document_path,
)
from chatbot.rag.chunking_schemas import (
    CHUNK_QUALITY_STATUS_DEFINITIONS,
    ChunkingFailure,
    ChunkingManifest,
    ChunkingSummary,
    DocumentChunkInventoryEntry,
    MedicalSection,
    MedicalTextChunk,
)
from chatbot.rag.collection_config import CollectionConfig
from chatbot.rag.collection_schemas import CandidateMedicalDocument, CollectionManifest
from chatbot.rag.extraction_schemas import ExtractedDocument, ExtractionManifest
from chatbot.rag.medical_chunker import MedicalChunkingError, chunk_document_sections
from chatbot.rag.medical_text_cleaner import (
    MedicalTextCleaningError,
    clean_extracted_document,
    compute_extracted_document_sha256,
)
from chatbot.rag.organization_verifier import _atomic_write_json
from chatbot.rag.section_builder import SectionBuilderError, build_medical_sections
from chatbot.rag.source_config import SUPPORTED_MEDICAL_DOMAINS, SourceRegistryConfig
from chatbot.rag.source_registry import MedicalSourceRegistry


class ChunkingPipeline:
    """Fail-closed, idempotent cleaning and chunking pipeline."""

    def __init__(
        self,
        *,
        registry_config: SourceRegistryConfig | None = None,
        collection_config: CollectionConfig | None = None,
        chunking_config: ChunkingConfig | None = None,
    ) -> None:
        self.registry_config = (
            registry_config if registry_config is not None else SourceRegistryConfig()
        )
        if collection_config is not None:
            self.collection_config = collection_config
        elif registry_config is not None:
            self.collection_config = CollectionConfig(
                medical_kb_dir=self.registry_config.medical_kb_dir,
                source_registry_dir=self.registry_config.source_registry_dir,
            )
        else:
            self.collection_config = CollectionConfig()

        self.chunking_config = (
            chunking_config if chunking_config is not None else ChunkingConfig()
        )

    def _load_candidate_metadata(self, source_id: str) -> CandidateMedicalDocument | None:
        mpath = self.chunking_config.metadata_dir / f"{source_id}.json"
        if not mpath.is_file():
            return None
        raw = json.loads(mpath.read_text(encoding="utf-8"))
        return CandidateMedicalDocument(
            discovery=raw["discovery"],
            license_evidence=raw["license_evidence"],
            usage_permission=raw["usage_permission"],
            source_authenticity_verified=raw.get("download_result", {}).get("status") == "DOWNLOADED",
            clinical_review_status=raw.get("clinical_review_status", "PENDING"),
            ingestion_allowed=raw.get("ingestion_allowed", False),
            patient_facing_allowed=raw.get("patient_facing_allowed", False),
        )

    def run(
        self,
        *,
        reference_utc: datetime | None = None,
    ) -> tuple[ChunkingManifest, tuple[MedicalTextChunk, ...]]:
        """
        Process all permitted, verified, extraction-PASS candidate documents cleanly.

        Excludes REVIEW_REQUIRED, BLOCKED, FAILED, stale, and unpermitted docs cleanly
        and writes outputs strictly inside cleaned_candidate_review/, chunks/candidate_review/,
        and metadata/chunking/.
        """
        cfg = self.chunking_config
        now_utc_dt = reference_utc if reference_utc is not None else datetime.now(timezone.utc)
        now_iso = now_utc_dt.isoformat()

        if not cfg.extraction_manifest_path.is_file():
            raise FileNotFoundError(
                f"Required extraction_manifest.json not found: {cfg.extraction_manifest_path}"
            )
        ext_manifest = ExtractionManifest.model_validate_json(
            cfg.extraction_manifest_path.read_text(encoding="utf-8")
        )

        dl_time_by_id: dict[str, str] = {}
        if self.collection_config.collection_manifest_path.is_file():
            col_manifest = CollectionManifest.model_validate_json(
                self.collection_config.collection_manifest_path.read_text(encoding="utf-8")
            )
            for dl in col_manifest.downloaded_documents:
                dl_time_by_id[dl.source_id] = dl.downloaded_at_utc

        registry = MedicalSourceRegistry.load(self.registry_config)
        orgs_by_id = {o.organization_id: o for o in registry.list_organizations()}
        docs_by_id = {d.source_id: d for d in registry.list_documents()}

        cfg.cleaned_candidate_review_dir.mkdir(parents=True, exist_ok=True)
        cfg.chunks_candidate_review_dir.mkdir(parents=True, exist_ok=True)
        cfg.chunking_metadata_dir.mkdir(parents=True, exist_ok=True)

        all_chunks: list[MedicalTextChunk] = []
        inventory: list[DocumentChunkInventoryEntry] = []
        failures_and_exclusions: list[ChunkingFailure] = []

        docs_permitted = 0
        docs_cleaned = 0
        docs_chunked = 0
        docs_blocked = 0
        docs_review_req = 0
        docs_failed = 0

        total_orig_blocks = 0
        total_cleaned_blocks = 0
        total_sections = 0
        total_unique_chunks = 0
        total_dup_chunks = 0
        total_oversized_chunks = 0
        total_excluded_blocks_in_chunked = 0
        total_orig_blocks_in_chunked = 0
        total_covered_blocks_in_chunked = 0
        represented_domains: set[str] = set()

        for entry in ext_manifest.inventory:
            sid = entry.source_id
            reg_doc = docs_by_id.get(sid)
            ext_out_path = cfg.candidate_review_dir / (entry.output_filename or f"{sid}.json")

            # 1. Upstream REVIEW_REQUIRED / BLOCKED / FAILED exclusion
            if entry.extraction_quality_status != "PASS":
                if entry.extraction_quality_status == "REVIEW_REQUIRED" and cfg.exclude_review_required_docs:
                    reason = (
                        f"Excluded due to unresolved upstream REVIEW_REQUIRED extraction status: "
                        + ("; ".join(entry.warnings) or "missing upstream metadata or hub layout")
                    )
                    docs_review_req += 1
                    docs_blocked += 1
                    failures_and_exclusions.append(
                        ChunkingFailure(
                            source_id=sid,
                            organization_id=entry.organization_id,
                            document_title=entry.document_title,
                            quality_status="REVIEW_REQUIRED",
                            reasons=(reason,),
                            warnings=entry.warnings,
                            recorded_at_utc=now_iso,
                        )
                    )
                    inventory.append(
                        DocumentChunkInventoryEntry(
                            source_id=sid,
                            organization_id=entry.organization_id,
                            document_title=entry.document_title,
                            original_extraction_quality_status=entry.extraction_quality_status,
                            final_technical_quality_status="BLOCKED",
                            cleaning_permission="EXCLUDED_UNRESOLVED_EXTRACTION",
                            source_freshness_status="FRESH",
                            original_content_block_count=entry.content_block_count,
                            cleaned_content_block_count=0,
                            medical_section_count=0,
                            chunk_count=0,
                            min_estimated_tokens=0,
                            avg_estimated_tokens=0.0,
                            max_estimated_tokens=0,
                            oversized_chunk_count=0,
                            source_coverage_ratio=0.0,
                            excluded_block_count=entry.content_block_count,
                            clinical_review_status="PENDING",
                            ingestion_allowed=False,
                            patient_facing_allowed=False,
                            output_filename=None,
                            warnings=entry.warnings,
                            exclusion_or_failure_reasons=(reason,),
                        )
                    )
                    continue

                reason = f"Upstream extraction status is '{entry.extraction_quality_status}'."
                docs_blocked += 1
                failures_and_exclusions.append(
                    ChunkingFailure(
                        source_id=sid,
                        organization_id=entry.organization_id,
                        document_title=entry.document_title,
                        quality_status="BLOCKED",
                        reasons=(reason,),
                        recorded_at_utc=now_iso,
                    )
                )
                inventory.append(
                    DocumentChunkInventoryEntry(
                        source_id=sid,
                        organization_id=entry.organization_id,
                        document_title=entry.document_title,
                        original_extraction_quality_status=entry.extraction_quality_status,
                        final_technical_quality_status="BLOCKED",
                        cleaning_permission="BLOCKED",
                        source_freshness_status="NOT_SPECIFIED",
                        original_content_block_count=entry.content_block_count,
                        cleaned_content_block_count=0,
                        medical_section_count=0,
                        chunk_count=0,
                        min_estimated_tokens=0,
                        avg_estimated_tokens=0.0,
                        max_estimated_tokens=0,
                        oversized_chunk_count=0,
                        source_coverage_ratio=0.0,
                        excluded_block_count=entry.content_block_count,
                        clinical_review_status="PENDING",
                        ingestion_allowed=False,
                        patient_facing_allowed=False,
                        output_filename=None,
                        exclusion_or_failure_reasons=(reason,),
                    )
                )
                continue

            # 2. Verify registry & extracted file integrity
            if reg_doc is None or not ext_out_path.is_file():
                reason = f"Missing registry record or extracted artifact for '{sid}'."
                docs_failed += 1
                failures_and_exclusions.append(
                    ChunkingFailure(
                        source_id=sid,
                        organization_id=entry.organization_id,
                        document_title=entry.document_title,
                        quality_status="FAILED",
                        reasons=(reason,),
                        recorded_at_utc=now_iso,
                    )
                )
                inventory.append(
                    DocumentChunkInventoryEntry(
                        source_id=sid,
                        organization_id=entry.organization_id,
                        document_title=entry.document_title,
                        original_extraction_quality_status=entry.extraction_quality_status,
                        final_technical_quality_status="FAILED",
                        cleaning_permission="UNKNOWN",
                        source_freshness_status="NOT_SPECIFIED",
                        original_content_block_count=entry.content_block_count,
                        cleaned_content_block_count=0,
                        medical_section_count=0,
                        chunk_count=0,
                        min_estimated_tokens=0,
                        avg_estimated_tokens=0.0,
                        max_estimated_tokens=0,
                        oversized_chunk_count=0,
                        source_coverage_ratio=0.0,
                        excluded_block_count=entry.content_block_count,
                        clinical_review_status="PENDING",
                        ingestion_allowed=False,
                        patient_facing_allowed=False,
                        output_filename=None,
                        exclusion_or_failure_reasons=(reason,),
                    )
                )
                continue

            ext_bytes = ext_out_path.read_bytes()
            ext_sha = compute_extracted_document_sha256(ext_bytes)
            ext_doc = ExtractedDocument.model_validate_json(ext_bytes.decode("utf-8"))

            raw_file = cfg.medical_kb_dir / ext_doc.raw_file_path
            if (
                not raw_file.is_file()
                or not hmac.compare_digest(
                    hashlib.sha256(raw_file.read_bytes()).hexdigest(),
                    reg_doc.file_sha256 or "",
                )
                or not hmac.compare_digest(ext_doc.raw_file_sha256, reg_doc.file_sha256 or "")
            ):
                reason = f"Raw file or extracted document SHA256 integrity mismatch for '{sid}'."
                docs_failed += 1
                failures_and_exclusions.append(
                    ChunkingFailure(
                        source_id=sid,
                        organization_id=reg_doc.organization_id,
                        document_title=reg_doc.document_title,
                        quality_status="FAILED",
                        reasons=(reason,),
                        recorded_at_utc=now_iso,
                    )
                )
                inventory.append(
                    DocumentChunkInventoryEntry(
                        source_id=sid,
                        organization_id=reg_doc.organization_id,
                        document_title=reg_doc.document_title,
                        original_extraction_quality_status=entry.extraction_quality_status,
                        final_technical_quality_status="FAILED",
                        cleaning_permission="BLOCKED_INTEGRITY_MISMATCH",
                        source_freshness_status="NOT_SPECIFIED",
                        original_content_block_count=len(ext_doc.content_blocks),
                        cleaned_content_block_count=0,
                        medical_section_count=0,
                        chunk_count=0,
                        min_estimated_tokens=0,
                        avg_estimated_tokens=0.0,
                        max_estimated_tokens=0,
                        oversized_chunk_count=0,
                        source_coverage_ratio=0.0,
                        excluded_block_count=len(ext_doc.content_blocks),
                        clinical_review_status="PENDING",
                        ingestion_allowed=False,
                        patient_facing_allowed=False,
                        output_filename=None,
                        exclusion_or_failure_reasons=(reason,),
                    )
                )
                continue

            # 3. Verify explicit permissions and source freshness
            org = orgs_by_id.get(reg_doc.organization_id)
            cand_meta = self._load_candidate_metadata(sid)
            provenance, perm_meta, block_reasons = build_chunk_provenance_and_permissions(
                registry_doc=reg_doc,
                organization=org,
                policy=registry.policy,
                extracted_doc=ext_doc,
                extracted_document_sha256=ext_sha,
                candidate_meta=cand_meta,
                downloaded_at_utc=dl_time_by_id.get(sid),
                config=cfg,
                reference_utc=now_utc_dt,
            )

            if not perm_meta.chunking_permitted or block_reasons:
                docs_blocked += 1
                failures_and_exclusions.append(
                    ChunkingFailure(
                        source_id=sid,
                        organization_id=reg_doc.organization_id,
                        document_title=reg_doc.document_title,
                        quality_status="BLOCKED",
                        reasons=block_reasons or ("Blocked by permission or freshness gate.",),
                        recorded_at_utc=now_iso,
                    )
                )
                inventory.append(
                    DocumentChunkInventoryEntry(
                        source_id=sid,
                        organization_id=reg_doc.organization_id,
                        document_title=reg_doc.document_title,
                        original_extraction_quality_status=entry.extraction_quality_status,
                        final_technical_quality_status="BLOCKED",
                        cleaning_permission="BLOCKED",
                        source_freshness_status=perm_meta.freshness_status,
                        original_content_block_count=len(ext_doc.content_blocks),
                        cleaned_content_block_count=0,
                        medical_section_count=0,
                        chunk_count=0,
                        min_estimated_tokens=0,
                        avg_estimated_tokens=0.0,
                        max_estimated_tokens=0,
                        oversized_chunk_count=0,
                        source_coverage_ratio=0.0,
                        excluded_block_count=len(ext_doc.content_blocks),
                        clinical_review_status="PENDING",
                        ingestion_allowed=False,
                        patient_facing_allowed=False,
                        output_filename=None,
                        exclusion_or_failure_reasons=block_reasons,
                    )
                )
                continue

            docs_permitted += 1
            total_orig_blocks += len(ext_doc.content_blocks)

            # 4. Clean conservatively + validate strict medical text preservation
            try:
                cleaning_res = clean_extracted_document(
                    ext_doc,
                    extracted_document_sha256=ext_sha,
                    cleaning_version=cfg.cleaning_version,
                )
            except MedicalTextCleaningError as error:
                docs_failed += 1
                reason_tup = (str(error),)
                failures_and_exclusions.append(
                    ChunkingFailure(
                        source_id=sid,
                        organization_id=reg_doc.organization_id,
                        document_title=reg_doc.document_title,
                        quality_status="FAILED",
                        reasons=reason_tup,
                        recorded_at_utc=now_iso,
                    )
                )
                inventory.append(
                    DocumentChunkInventoryEntry(
                        source_id=sid,
                        organization_id=reg_doc.organization_id,
                        document_title=reg_doc.document_title,
                        original_extraction_quality_status=entry.extraction_quality_status,
                        final_technical_quality_status="FAILED",
                        cleaning_permission="VERIFIED_ALLOWED",
                        source_freshness_status=perm_meta.freshness_status,
                        original_content_block_count=len(ext_doc.content_blocks),
                        cleaned_content_block_count=0,
                        medical_section_count=0,
                        chunk_count=0,
                        min_estimated_tokens=0,
                        avg_estimated_tokens=0.0,
                        max_estimated_tokens=0,
                        oversized_chunk_count=0,
                        source_coverage_ratio=0.0,
                        excluded_block_count=len(ext_doc.content_blocks),
                        clinical_review_status="PENDING",
                        ingestion_allowed=False,
                        patient_facing_allowed=False,
                        output_filename=None,
                        exclusion_or_failure_reasons=reason_tup,
                    )
                )
                continue

            if not cleaning_res.preservation_result.passed:
                docs_failed += 1
                reason_tup = cleaning_res.preservation_result.flags or (
                    "Medical text preservation check failed.",
                )
                failures_and_exclusions.append(
                    ChunkingFailure(
                        source_id=sid,
                        organization_id=reg_doc.organization_id,
                        document_title=reg_doc.document_title,
                        quality_status="FAILED",
                        reasons=reason_tup,
                        recorded_at_utc=now_iso,
                    )
                )
                inventory.append(
                    DocumentChunkInventoryEntry(
                        source_id=sid,
                        organization_id=reg_doc.organization_id,
                        document_title=reg_doc.document_title,
                        original_extraction_quality_status=entry.extraction_quality_status,
                        final_technical_quality_status="FAILED",
                        cleaning_permission="VERIFIED_ALLOWED",
                        source_freshness_status=perm_meta.freshness_status,
                        original_content_block_count=len(ext_doc.content_blocks),
                        cleaned_content_block_count=len(cleaning_res.cleaned_blocks),
                        medical_section_count=0,
                        chunk_count=0,
                        min_estimated_tokens=0,
                        avg_estimated_tokens=0.0,
                        max_estimated_tokens=0,
                        oversized_chunk_count=0,
                        source_coverage_ratio=0.0,
                        excluded_block_count=len(ext_doc.content_blocks),
                        clinical_review_status="PENDING",
                        ingestion_allowed=False,
                        patient_facing_allowed=False,
                        output_filename=None,
                        exclusion_or_failure_reasons=reason_tup,
                    )
                )
                continue

            docs_cleaned += 1
            total_cleaned_blocks += len(cleaning_res.cleaned_blocks)

            # 5. Section construction + chunking + quality verification
            try:
                sections: tuple[MedicalSection, ...] = build_medical_sections(cleaning_res)
                doc_chunks = chunk_document_sections(
                    cleaning_result=cleaning_res,
                    sections=sections,
                    registry_doc=reg_doc,
                    license_reference=perm_meta.license_reference,
                    attribution_requirements=perm_meta.attribution_requirements,
                    usage_restrictions=perm_meta.usage_restrictions,
                    refresh_requirements=perm_meta.refresh_requirements,
                    config=cfg,
                )
                if len(all_chunks) + len(doc_chunks) > cfg.max_total_chunks:
                    raise MedicalChunkingError(
                        f"Total corpus chunk count exceeds limit ({cfg.max_total_chunks}); silent truncation prohibited."
                    )
            except (SectionBuilderError, MedicalChunkingError) as error:
                docs_failed += 1
                reason_tup = (str(error),)
                failures_and_exclusions.append(
                    ChunkingFailure(
                        source_id=sid,
                        organization_id=reg_doc.organization_id,
                        document_title=reg_doc.document_title,
                        quality_status="FAILED",
                        reasons=reason_tup,
                        recorded_at_utc=now_iso,
                    )
                )
                inventory.append(
                    DocumentChunkInventoryEntry(
                        source_id=sid,
                        organization_id=reg_doc.organization_id,
                        document_title=reg_doc.document_title,
                        original_extraction_quality_status=entry.extraction_quality_status,
                        final_technical_quality_status="FAILED",
                        cleaning_permission="VERIFIED_ALLOWED",
                        source_freshness_status=perm_meta.freshness_status,
                        original_content_block_count=len(ext_doc.content_blocks),
                        cleaned_content_block_count=len(cleaning_res.cleaned_blocks),
                        medical_section_count=0,
                        chunk_count=0,
                        min_estimated_tokens=0,
                        avg_estimated_tokens=0.0,
                        max_estimated_tokens=0,
                        oversized_chunk_count=0,
                        source_coverage_ratio=0.0,
                        excluded_block_count=len(ext_doc.content_blocks),
                        clinical_review_status="PENDING",
                        ingestion_allowed=False,
                        patient_facing_allowed=False,
                        output_filename=None,
                        exclusion_or_failure_reasons=reason_tup,
                    )
                )
                continue

            q_res = validate_document_chunks(
                extracted_doc=ext_doc,
                cleaning_result=cleaning_res,
                chunks=doc_chunks,
                provenance=provenance,
                permissions=perm_meta,
                config=cfg,
            )

            if q_res.quality_status == "FAILED":
                docs_failed += 1
                reason_tup = q_res.failure_reasons or ("Chunk validation failed.",)
                failures_and_exclusions.append(
                    ChunkingFailure(
                        source_id=sid,
                        organization_id=reg_doc.organization_id,
                        document_title=reg_doc.document_title,
                        quality_status="FAILED",
                        reasons=reason_tup,
                        warnings=q_res.warnings,
                        recorded_at_utc=now_iso,
                    )
                )
                inventory.append(
                    DocumentChunkInventoryEntry(
                        source_id=sid,
                        organization_id=reg_doc.organization_id,
                        document_title=reg_doc.document_title,
                        original_extraction_quality_status=entry.extraction_quality_status,
                        final_technical_quality_status="FAILED",
                        cleaning_permission="VERIFIED_ALLOWED",
                        source_freshness_status=perm_meta.freshness_status,
                        original_content_block_count=len(ext_doc.content_blocks),
                        cleaned_content_block_count=len(cleaning_res.cleaned_blocks),
                        medical_section_count=len(sections),
                        chunk_count=0,
                        min_estimated_tokens=0,
                        avg_estimated_tokens=0.0,
                        max_estimated_tokens=0,
                        oversized_chunk_count=q_res.oversized_chunks,
                        source_coverage_ratio=q_res.source_coverage_ratio,
                        excluded_block_count=len(q_res.excluded_block_ids),
                        clinical_review_status="PENDING",
                        ingestion_allowed=False,
                        patient_facing_allowed=False,
                        output_filename=None,
                        warnings=q_res.warnings,
                        exclusion_or_failure_reasons=reason_tup,
                    )
                )
                continue

            if q_res.quality_status == "REVIEW_REQUIRED":
                docs_review_req += 1

            docs_chunked += 1
            total_sections += len(sections)
            total_unique_chunks += q_res.unique_chunks
            total_dup_chunks += q_res.duplicate_chunks
            total_oversized_chunks += q_res.oversized_chunks
            total_orig_blocks_in_chunked += q_res.original_block_count
            total_covered_blocks_in_chunked += q_res.covered_block_count
            total_excluded_blocks_in_chunked += len(q_res.excluded_block_ids)
            represented_domains.update(reg_doc.medical_domains)
            all_chunks.extend(doc_chunks)

            cleaned_out_path = resolve_cleaned_document_path(
                sid,
                cleaned_dir=cfg.cleaned_candidate_review_dir,
            )
            chunks_out_path = resolve_chunk_output_path(
                sid,
                chunks_candidate_review_dir=cfg.chunks_candidate_review_dir,
            )
            meta_out_path = resolve_chunking_metadata_path(
                sid,
                chunking_metadata_dir=cfg.chunking_metadata_dir,
            )

            _atomic_write_json(cleaned_out_path, cleaning_res.model_dump(mode="json"))
            _atomic_write_json(
                chunks_out_path,
                {
                    "schema_version": CHUNKING_SCHEMA_VERSION,
                    "source_id": sid,
                    "chunk_count": len(doc_chunks),
                    "clinical_review_status": doc_chunks[0].clinical_review_status,
                    "ingestion_allowed": False,
                    "patient_facing_allowed": False,
                    "chunks": [c.model_dump(mode="json") for c in doc_chunks],
                },
            )

            meta_pkg = build_document_chunk_metadata_package(
                provenance=provenance,
                permissions=perm_meta,
                sections=sections,
                chunks=doc_chunks,
                quality_result=q_res,
                cleaned_output_relpath=f"processed/cleaned_candidate_review/{cleaned_out_path.name}",
                chunks_output_relpath=f"chunks/candidate_review/{chunks_out_path.name}",
                config=cfg,
            )
            _atomic_write_json(meta_out_path, meta_pkg)

            tok_lens = [c.estimated_token_count for c in doc_chunks]
            inventory.append(
                DocumentChunkInventoryEntry(
                    source_id=sid,
                    organization_id=reg_doc.organization_id,
                    document_title=reg_doc.document_title,
                    original_extraction_quality_status=entry.extraction_quality_status,
                    final_technical_quality_status=q_res.quality_status,
                    cleaning_permission="VERIFIED_ALLOWED",
                    source_freshness_status=perm_meta.freshness_status,
                    original_content_block_count=len(ext_doc.content_blocks),
                    cleaned_content_block_count=len(cleaning_res.cleaned_blocks),
                    medical_section_count=len(sections),
                    chunk_count=len(doc_chunks),
                    min_estimated_tokens=min(tok_lens) if tok_lens else 0,
                    avg_estimated_tokens=round(sum(tok_lens) / len(tok_lens), 2) if tok_lens else 0.0,
                    max_estimated_tokens=max(tok_lens) if tok_lens else 0,
                    oversized_chunk_count=q_res.oversized_chunks,
                    source_coverage_ratio=q_res.source_coverage_ratio,
                    excluded_block_count=len(q_res.excluded_block_ids),
                    clinical_review_status=doc_chunks[0].clinical_review_status,
                    ingestion_allowed=False,
                    patient_facing_allowed=False,
                    output_filename=chunks_out_path.name,
                    warnings=q_res.warnings,
                    exclusion_or_failure_reasons=q_res.failure_reasons,
                )
            )

        all_tok_counts = [c.estimated_token_count for c in all_chunks]
        overall_cov = (
            round(total_covered_blocks_in_chunked / total_orig_blocks_in_chunked, 4)
            if total_orig_blocks_in_chunked > 0
            else 0.0
        )
        ordered_domains = tuple(
            d for d in SUPPORTED_MEDICAL_DOMAINS if d in represented_domains
        )

        summary = ChunkingSummary(
            documents_inspected=len(ext_manifest.inventory),
            documents_permitted=docs_permitted,
            documents_cleaned=docs_cleaned,
            documents_chunked=docs_chunked,
            documents_blocked=docs_blocked,
            documents_requiring_review=docs_review_req,
            documents_failed=docs_failed,
            total_original_content_blocks=total_orig_blocks,
            total_cleaned_content_blocks=total_cleaned_blocks,
            total_sections=total_sections,
            total_chunks=len(all_chunks),
            unique_chunks=total_unique_chunks,
            duplicate_chunks_detected=total_dup_chunks,
            oversized_chunks=total_oversized_chunks,
            min_estimated_token_count=min(all_tok_counts) if all_tok_counts else 0,
            avg_estimated_token_count=(
                round(sum(all_tok_counts) / len(all_tok_counts), 2) if all_tok_counts else 0.0
            ),
            max_estimated_token_count=max(all_tok_counts) if all_tok_counts else 0,
            overall_source_coverage_ratio=overall_cov,
            total_excluded_blocks_in_chunked_docs=total_excluded_blocks_in_chunked,
            represented_medical_domains=ordered_domains,
            pending_clinical_reviews=docs_chunked,
            approved_clinical_reviews=0,
            production_eligible_documents=registry.get_summary().eligible_documents,
            production_eligible_chunks=0,
            clinical_use_allowed=False,
            patient_facing_allowed=False,
        )

        manifest = ChunkingManifest(
            schema_version=CHUNKING_SCHEMA_VERSION,
            generated_at_utc=now_iso,
            cleaning_version=cfg.cleaning_version,
            chunking_version=cfg.chunking_version,
            token_estimator_version=cfg.token_estimator_version,
            exact_embedding_tokenizer_verified=False,
            cleaned_candidate_review_dir="processed/cleaned_candidate_review",
            chunks_candidate_review_dir="chunks/candidate_review",
            chunking_metadata_dir="metadata/chunking",
            quality_status_definitions=dict(CHUNK_QUALITY_STATUS_DEFINITIONS),
            summary=summary,
            inventory=tuple(inventory),
            failures_and_exclusions=tuple(failures_and_exclusions),
        )
        _atomic_write_json(cfg.chunking_manifest_path, manifest.model_dump(mode="json"))
        return manifest, tuple(all_chunks)


def write_chunking_audit_reports(
    manifest: ChunkingManifest,
    chunks: tuple[MedicalTextChunk, ...],
    *,
    reports_dir: Path,
) -> tuple[Path, Path, Path]:
    """Generate structured chunk quality, comparison, and distribution statistics reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    quality_path = reports_dir / "chunk_quality_report.json"
    comparison_path = reports_dir / "chunk_quality_comparison.json"
    stats_path = reports_dir / "chunk_statistics.json"

    _atomic_write_json(
        quality_path,
        {
            "schema_version": manifest.schema_version,
            "generated_at_utc": manifest.generated_at_utc,
            "review_classification": "TECHNICAL_CHUNK_QUALITY_ONLY",
            "clinical_approval_granted": False,
            "exact_embedding_tokenizer_verified": False,
            "summary": manifest.summary.model_dump(mode="json"),
            "inventory": [row.model_dump(mode="json") for row in manifest.inventory],
            "excluded_or_failed": [f.model_dump(mode="json") for f in manifest.failures_and_exclusions],
        },
    )

    # Technical comparison excerpts: first chunk + any table chunk + any warning chunk per processed document
    chunks_by_doc: dict[str, list[MedicalTextChunk]] = {}
    for ch in chunks:
        chunks_by_doc.setdefault(ch.source_id, []).append(ch)

    comparisons: list[dict[str, Any]] = []
    for sid, doc_chunks in chunks_by_doc.items():
        picked: list[MedicalTextChunk] = [doc_chunks[0]]
        for ch in doc_chunks[1:]:
            if ch.warning_context and ch not in picked:
                picked.append(ch)
                break
        for ch in doc_chunks[1:]:
            if "Table:" in ch.chunk_text or "Systolic" in ch.chunk_text:
                if ch not in picked:
                    picked.append(ch)
                break

        comparisons.append({
            "source_id": sid,
            "organization_id": doc_chunks[0].organization_id,
            "document_title": doc_chunks[0].document_title,
            "review_classification": "TECHNICAL_COMPARISON_NOT_CLINICAL_REVIEW",
            "total_chunks": len(doc_chunks),
            "attribution_retained": doc_chunks[0].attribution_requirements,
            "refresh_requirements": doc_chunks[0].refresh_requirements,
            "clinical_review_status": doc_chunks[0].clinical_review_status,
            "sample_chunks": [
                {
                    "chunk_id": ch.chunk_id,
                    "chunk_index": ch.chunk_index,
                    "heading_path": list(ch.heading_path),
                    "original_block_ids": list(ch.original_block_ids),
                    "estimated_token_count": ch.estimated_token_count,
                    "has_overlap": ch.overlap_metadata.has_leading_overlap,
                    "warning_context_count": len(ch.warning_context),
                    "quality_status": ch.quality_status,
                    "excerpt": ch.chunk_text[:240],
                }
                for ch in picked[:3]
            ],
        })

    _atomic_write_json(
        comparison_path,
        {
            "schema_version": manifest.schema_version,
            "generated_at_utc": manifest.generated_at_utc,
            "review_classification": "TECHNICAL_CHUNKING_COMPARISON_ONLY",
            "clinical_review_performed": False,
            "processed_documents_compared": len(comparisons),
            "comparisons": comparisons,
        },
    )

    # Token distribution histogram
    toks = [c.estimated_token_count for c in chunks]
    buckets = {
        "le_100": sum(1 for t in toks if t <= 100),
        "101_to_179": sum(1 for t in toks if 101 <= t <= 179),
        "180_to_220_target": sum(1 for t in toks if 180 <= t <= 220),
        "221_to_256_max": sum(1 for t in toks if 221 <= t <= 256),
        "gt_256_oversized": sum(1 for t in toks if t > 256),
    }
    _atomic_write_json(
        stats_path,
        {
            "schema_version": manifest.schema_version,
            "generated_at_utc": manifest.generated_at_utc,
            "token_estimator_version": manifest.token_estimator_version,
            "exact_embedding_tokenizer_verified": False,
            "summary": manifest.summary.model_dump(mode="json"),
            "estimated_token_distribution": buckets,
        },
    )
    return quality_path, comparison_path, stats_path
