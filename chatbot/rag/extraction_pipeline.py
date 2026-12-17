"""
NutriCare AI - Offline Medical Document Extraction Pipeline.

Sequentially processes permitted local collected documents from
collection_manifest.json, enforces fail-closed permissions and resource bounds,
validates extraction quality, persists isolated candidate-review JSON artifacts
atomically, and generates extraction manifests and audit reports.

Never modifies raw files, source registry approval status, or clinical review status.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chatbot.rag.collection_config import CollectionConfig
from chatbot.rag.collection_schemas import CollectionManifest
from chatbot.rag.document_extractor import (
    DocumentExtractionBlockedError,
    DocumentExtractionFailedError,
    MedicalDocumentExtractor,
    build_failure_result,
)
from chatbot.rag.extraction_config import (
    EXTRACTION_SCHEMA_VERSION,
    ExtractionConfig,
    resolve_candidate_review_path,
    resolve_extraction_metadata_path,
)
from chatbot.rag.extraction_schemas import (
    ExtractedDocument,
    ExtractionFailureResult,
    ExtractionInventoryEntry,
    ExtractionManifest,
    ExtractionQualityResult,
    ExtractionSummary,
    QUALITY_STATUS_DEFINITIONS,
)
from chatbot.rag.organization_verifier import _atomic_write_json
from chatbot.rag.source_config import SourceRegistryConfig
from chatbot.rag.source_registry import MedicalSourceRegistry


class ExtractionPipeline:
    """Idempotent, fail-closed batch extraction pipeline into candidate_review/."""

    def __init__(
        self,
        *,
        registry_config: SourceRegistryConfig | None = None,
        collection_config: CollectionConfig | None = None,
        extraction_config: ExtractionConfig | None = None,
    ) -> None:
        self.registry_config = (
            registry_config if registry_config is not None else SourceRegistryConfig()
        )
        self.collection_config = (
            collection_config
            if collection_config is not None
            else (
                CollectionConfig(
                    medical_kb_dir=self.registry_config.medical_kb_dir,
                    source_registry_dir=self.registry_config.source_registry_dir,
                )
                if registry_config is not None
                else CollectionConfig()
            )
        )
        self.extraction_config = (
            extraction_config if extraction_config is not None else ExtractionConfig()
        )
        self.extractor = MedicalDocumentExtractor(
            registry_config=self.registry_config,
            collection_config=self.collection_config,
            extraction_config=self.extraction_config,
        )

    def run(
        self,
        *,
        min_prose_chars: int = 300,
    ) -> tuple[ExtractionManifest, tuple[ExtractedDocument, ...]]:
        """
        Execute sequential extraction over all collected documents in collection_manifest.json.

        Persists:
        - knowledge_base/medical/processed/candidate_review/<source_id>.json
        - knowledge_base/medical/metadata/extraction/<source_id>.json
        - knowledge_base/medical/sources/extraction_manifest.json
        """
        cpath = self.extraction_config.collection_manifest_path
        if not cpath.is_file():
            raise FileNotFoundError(
                f"Required collection_manifest.json not found: {cpath}"
            )
        manifest_in = CollectionManifest.model_validate_json(
            cpath.read_text(encoding="utf-8")
        )
        registry = MedicalSourceRegistry.load(self.registry_config)
        docs_by_id = {d.source_id: d for d in registry.list_documents()}

        self.extraction_config.candidate_review_dir.mkdir(parents=True, exist_ok=True)
        self.extraction_config.extraction_metadata_dir.mkdir(parents=True, exist_ok=True)

        extracted_docs: list[ExtractedDocument] = []
        inventory: list[ExtractionInventoryEntry] = []
        failures: list[ExtractionFailureResult] = []

        permitted_count = 0
        pass_count = 0
        review_req_count = 0
        blocked_count = 0
        failed_count = 0
        html_count = 0
        pdf_count = 0
        text_count = 0

        total_chars = 0
        total_words = 0
        total_blocks = 0
        total_headings = 0
        total_paragraphs = 0
        total_lists = 0
        total_tables = 0
        total_warnings = 0
        total_references = 0

        for dl_entry in manifest_in.downloaded_documents:
            sid = dl_entry.source_id
            reg_doc = docs_by_id.get(sid)
            doc_title = reg_doc.document_title if reg_doc else sid
            org_id = reg_doc.organization_id if reg_doc else "unknown"
            doc_fmt = reg_doc.document_type if reg_doc else "html"
            if doc_fmt not in ("html", "pdf", "txt", "md"):
                doc_fmt = "html"

            try:
                ext_doc, q_res = self.extractor.extract_document(
                    sid,
                    require_manifest_membership=True,
                    min_prose_chars=min_prose_chars,
                )
            except DocumentExtractionBlockedError as error:
                blocked_count += 1
                reason_tup = (str(error),)
                failures.append(
                    build_failure_result(
                        source_id=sid,
                        organization_id=org_id,
                        document_title=doc_title,
                        document_format=doc_fmt,
                        quality_status="BLOCKED",
                        reasons=reason_tup,
                    )
                )
                inventory.append(
                    ExtractionInventoryEntry(
                        source_id=sid,
                        organization_id=org_id,
                        document_title=doc_title,
                        document_format=doc_fmt,
                        raw_file_path=dl_entry.local_file_path or "",
                        raw_file_size_bytes=dl_entry.file_size_bytes,
                        extraction_permission_status="BLOCKED",
                        extraction_quality_status="BLOCKED",
                        extracted_char_count=0,
                        extracted_word_count=0,
                        content_block_count=0,
                        heading_count=0,
                        paragraph_count=0,
                        list_count=0,
                        table_count=0,
                        warning_count=0,
                        reference_count=0,
                        clinical_review_status="PENDING",
                        ingestion_allowed=False,
                        patient_facing_allowed=False,
                        output_filename=None,
                        failure_reasons=reason_tup,
                    )
                )
                continue
            except DocumentExtractionFailedError as error:
                failed_count += 1
                reason_tup = (str(error),)
                failures.append(
                    build_failure_result(
                        source_id=sid,
                        organization_id=org_id,
                        document_title=doc_title,
                        document_format=doc_fmt,
                        quality_status="FAILED",
                        reasons=reason_tup,
                    )
                )
                inventory.append(
                    ExtractionInventoryEntry(
                        source_id=sid,
                        organization_id=org_id,
                        document_title=doc_title,
                        document_format=doc_fmt,
                        raw_file_path=dl_entry.local_file_path or "",
                        raw_file_size_bytes=dl_entry.file_size_bytes,
                        extraction_permission_status="VERIFIED_ALLOWED",
                        extraction_quality_status="FAILED",
                        extracted_char_count=0,
                        extracted_word_count=0,
                        content_block_count=0,
                        heading_count=0,
                        paragraph_count=0,
                        list_count=0,
                        table_count=0,
                        warning_count=0,
                        reference_count=0,
                        clinical_review_status="PENDING",
                        ingestion_allowed=False,
                        patient_facing_allowed=False,
                        output_filename=None,
                        failure_reasons=reason_tup,
                    )
                )
                continue

            permitted_count += 1
            if q_res.quality_status == "PASS":
                pass_count += 1
            elif q_res.quality_status == "REVIEW_REQUIRED":
                review_req_count += 1

            if ext_doc.document_format == "html":
                html_count += 1
            elif ext_doc.document_format == "pdf":
                pdf_count += 1
            else:
                text_count += 1

            stats = ext_doc.statistics
            total_chars += stats.extracted_char_count
            total_words += stats.extracted_word_count
            total_blocks += stats.content_block_count
            total_headings += stats.heading_count
            total_paragraphs += stats.paragraph_count
            total_lists += stats.list_count
            total_tables += stats.table_count
            total_warnings += stats.warning_count
            total_references += stats.reference_count

            review_out_path = resolve_candidate_review_path(
                sid,
                candidate_review_dir=self.extraction_config.candidate_review_dir,
            )
            meta_out_path = resolve_extraction_metadata_path(
                sid,
                extraction_metadata_dir=self.extraction_config.extraction_metadata_dir,
            )

            doc_payload = ext_doc.model_dump(mode="json")
            _atomic_write_json(review_out_path, doc_payload)

            content_sha256 = hashlib.sha256(
                json.dumps(doc_payload["content_blocks"], sort_keys=True).encode("utf-8")
            ).hexdigest()
            rel_output = f"processed/candidate_review/{review_out_path.name}"

            meta_payload: dict[str, Any] = {
                "schema_version": EXTRACTION_SCHEMA_VERSION,
                "source_id": sid,
                "organization_id": ext_doc.organization_id,
                "raw_file_path": ext_doc.raw_file_path,
                "raw_file_sha256": ext_doc.raw_file_sha256,
                "candidate_review_output_path": rel_output,
                "extracted_content_blocks_sha256": content_sha256,
                "extraction_timestamp": ext_doc.extraction_timestamp,
                "extraction_method": ext_doc.extraction_method,
                "parser_version": ext_doc.parser_version,
                "quality_result": q_res.model_dump(mode="json"),
                "clinical_review_status": ext_doc.clinical_review_status,
                "ingestion_allowed": False,
                "patient_facing_allowed": False,
            }
            _atomic_write_json(meta_out_path, meta_payload)

            extracted_docs.append(ext_doc)
            inventory.append(
                ExtractionInventoryEntry(
                    source_id=sid,
                    organization_id=ext_doc.organization_id,
                    document_title=ext_doc.document_title,
                    document_format=ext_doc.document_format,
                    raw_file_path=ext_doc.raw_file_path,
                    raw_file_size_bytes=stats.raw_file_size_bytes,
                    extraction_permission_status="VERIFIED_ALLOWED",
                    extraction_quality_status=q_res.quality_status,
                    extracted_char_count=stats.extracted_char_count,
                    extracted_word_count=stats.extracted_word_count,
                    content_block_count=stats.content_block_count,
                    heading_count=stats.heading_count,
                    paragraph_count=stats.paragraph_count,
                    list_count=stats.list_count,
                    table_count=stats.table_count,
                    warning_count=stats.warning_count,
                    reference_count=stats.reference_count,
                    clinical_review_status=ext_doc.clinical_review_status,
                    ingestion_allowed=False,
                    patient_facing_allowed=False,
                    output_filename=review_out_path.name,
                    warnings=q_res.warnings,
                    failure_reasons=q_res.failure_reasons,
                )
            )

        summary = ExtractionSummary(
            total_collected_documents=len(manifest_in.downloaded_documents),
            documents_permitted_for_extraction=permitted_count,
            successfully_extracted_pass=pass_count,
            documents_requiring_technical_review=review_req_count,
            blocked_documents=blocked_count,
            failed_extractions=failed_count,
            html_documents_extracted=html_count,
            pdf_documents_extracted=pdf_count,
            text_documents_extracted=text_count,
            total_extracted_characters=total_chars,
            total_extracted_words=total_words,
            total_content_blocks=total_blocks,
            total_headings=total_headings,
            total_paragraphs=total_paragraphs,
            total_lists=total_lists,
            total_tables=total_tables,
            total_warning_blocks=total_warnings,
            total_reference_blocks=total_references,
            pending_clinical_reviews=sum(
                1 for d in extracted_docs if d.clinical_review_status == "PENDING"
            ),
            approved_clinical_reviews=0,
            eligible_for_production_ingestion=registry.get_summary().eligible_documents,
        )

        extraction_manifest = ExtractionManifest(
            schema_version=EXTRACTION_SCHEMA_VERSION,
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
            parser_version=self.extraction_config.parser_version,
            candidate_review_dir="processed/candidate_review",
            extraction_metadata_dir="metadata/extraction",
            quality_status_definitions=dict(QUALITY_STATUS_DEFINITIONS),
            summary=summary,
            inventory=tuple(inventory),
            failures=tuple(failures),
        )
        _atomic_write_json(
            self.extraction_config.extraction_manifest_path,
            extraction_manifest.model_dump(mode="json"),
        )
        return extraction_manifest, tuple(extracted_docs)


def write_audit_reports(
    manifest: ExtractionManifest,
    extracted_docs: tuple[ExtractedDocument, ...],
    *,
    reports_dir: Path,
    collection_blocked_count: int = 0,
) -> tuple[Path, Path]:
    """
    Generate structured extraction quality and technical comparison reports.

    Comparison snippets are bounded short excerpts labeled as technical review
    (not clinical review) and omit full document text.
    """
    reports_dir.mkdir(parents=True, exist_ok=True)
    quality_path = reports_dir / "extraction_quality_report.json"
    comparison_path = reports_dir / "extraction_comparison_report.json"

    quality_payload = {
        "schema_version": manifest.schema_version,
        "generated_at_utc": manifest.generated_at_utc,
        "parser_version": manifest.parser_version,
        "review_type": "TECHNICAL_EXTRACTION_QUALITY_ONLY",
        "clinical_approval_granted": False,
        "collection_stage_blocked_documents": collection_blocked_count,
        "summary": manifest.summary.model_dump(mode="json"),
        "review_required_documents": [
            entry.model_dump(mode="json")
            for entry in manifest.inventory
            if entry.extraction_quality_status == "REVIEW_REQUIRED"
        ],
        "failed_or_blocked_documents": [
            f.model_dump(mode="json") for f in manifest.failures
        ],
        "inventory": [entry.model_dump(mode="json") for entry in manifest.inventory],
    }
    _atomic_write_json(quality_path, quality_payload)

    # Pick one representative extracted document per represented organization cleanly
    reps_by_org: dict[str, ExtractedDocument] = {}
    for doc in extracted_docs:
        if doc.organization_id not in reps_by_org:
            reps_by_org[doc.organization_id] = doc

    comparisons: list[dict[str, Any]] = []
    for org_id, doc in reps_by_org.items():
        headings = [
            b.original_text for b in doc.content_blocks if b.block_type == "heading"
        ][:6]
        sample_excerpts = [
            {
                "block_id": b.block_id,
                "block_type": b.block_type,
                "source_location": b.source_location,
                "excerpt": b.original_text[:180],
            }
            for b in doc.content_blocks
            if b.block_type in ("paragraph", "unordered_list", "ordered_list", "table", "warning", "note")
        ][:4]
        comparisons.append({
            "organization_id": org_id,
            "source_id": doc.source_id,
            "document_title": doc.document_title,
            "review_classification": "TECHNICAL_COMPARISON_NOT_CLINICAL_REVIEW",
            "quality_status": doc.extraction_quality_status,
            "raw_file_path": doc.raw_file_path,
            "output_file": f"processed/candidate_review/{doc.source_id}.json",
            "attribution_preserved": doc.attribution_requirements,
            "sample_headings": headings,
            "sample_excerpts": sample_excerpts,
            "statistics": doc.statistics.model_dump(mode="json"),
            "warnings": list(doc.extraction_warnings),
        })

    comparison_payload = {
        "schema_version": manifest.schema_version,
        "generated_at_utc": manifest.generated_at_utc,
        "review_classification": "TECHNICAL_EXTRACTION_COMPARISON_ONLY",
        "clinical_review_performed": False,
        "organizations_compared": list(reps_by_org.keys()),
        "samples": comparisons,
    }
    _atomic_write_json(comparison_path, comparison_payload)
    return quality_path, comparison_path
