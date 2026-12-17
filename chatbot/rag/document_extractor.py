"""
NutriCare AI - Single-Document Medical Extraction Orchestrator.

Extracts a registered, permitted local medical document into structured
candidate-review JSON after verifying organization approval, license and
local extraction permissions, collection manifest membership, filesystem
containment, magic bytes, and SHA256 file integrity.

Supports strict wall-clock and optional killable OS-subprocess timeout
enforcement without making any network requests or enabling production ingestion.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, TypeVar

from chatbot.rag.collection_config import (
    CANDIDATE_METADATA_DIR,
    CollectionConfig,
)
from chatbot.rag.collection_schemas import CandidateMedicalDocument, CollectionManifest
from chatbot.rag.content_structure import compute_block_statistics
from chatbot.rag.document_integrity import verify_document_integrity
from chatbot.rag.extraction_config import (
    EXTRACTION_SCHEMA_VERSION,
    ExtractionConfig,
    ExtractionConfigError,
    resolve_candidate_review_path,
)
from chatbot.rag.extraction_schemas import (
    DocumentPermissionMetadata,
    ExtractedDocument,
    ExtractionFailureResult,
    ExtractionMethod,
    ExtractionQualityResult,
    ExtractionStatistics,
)
from chatbot.rag.extraction_validator import validate_extracted_document
from chatbot.rag.html_extractor import HtmlExtractionError, extract_html_file
from chatbot.rag.license_verifier import assess_license_and_permissions
from chatbot.rag.pdf_extractor import PdfExtractionError, extract_pdf_file
from chatbot.rag.source_config import SourceConfigError, SourceRegistryConfig, resolve_safe_path
from chatbot.rag.source_registry import MedicalSourceRegistry, SourceRegistryError
from chatbot.rag.source_schemas import (
    MedicalDocumentMetadata,
    MedicalSourceOrganization,
    MedicalSourcePolicy,
)
from chatbot.rag.text_extractor import TextExtractionError, extract_text_file


_T = TypeVar("_T")


class DocumentExtractionBlockedError(PermissionError):
    """Raised when extraction is refused fail-closed due to policy or permission."""


class DocumentExtractionFailedError(RuntimeError):
    """Raised when parsing, timeout, integrity, or technical quality fails."""


class ParserTimeoutError(DocumentExtractionFailedError):
    """Raised when document extraction exceeds the configured timeout limit."""


def _detect_actual_format_from_bytes(file_path: Path) -> str | None:
    """Inspect magic bytes conservatively so extension spoofing cannot select the wrong parser."""
    head = file_path.read_bytes()[:4096]
    if b"\x00" in head:
        if head.lstrip().startswith((b"%PDF-1.", b"%PDF-2.")):
            return "pdf"
        return None
    stripped = head.lstrip()
    if stripped.startswith((b"%PDF-1.", b"%PDF-2.")):
        return "pdf"
    lowered = head.lower()
    if any(
        marker in lowered
        for marker in (b"<!doctype html", b"<html", b"<head", b"<body", b"<article", b"<main")
    ):
        return "html"
    suffix = file_path.suffix.lower()
    if suffix == ".md":
        return "md"
    if suffix == ".txt":
        return "txt"
    return None


def _run_with_timeout(
    fn: Callable[[], _T],
    timeout_seconds: float,
) -> _T:
    """Execute a parser callable under an explicit wall-clock deadline."""
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(fn)
    try:
        return future.result(timeout=timeout_seconds)
    except FutureTimeoutError:
        executor.shutdown(wait=False, cancel_futures=True)
        raise ParserTimeoutError(
            f"Parser execution timed out after {timeout_seconds} seconds."
        ) from None
    else:
        executor.shutdown(wait=True)


def run_bounded_subprocess_command(
    command: list[str],
    *,
    timeout_seconds: float,
    cwd: Path | None = None,
) -> tuple[int, str, str]:
    """
    Execute a bounded subprocess worker with guaranteed kill-on-timeout enforcement.

    Used by isolation checks and verification tests to guarantee stuck native
    parsers cannot run indefinitely.
    """
    try:
        completed = subprocess.run(
            command,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        return completed.returncode, completed.stdout, completed.stderr
    except subprocess.TimeoutExpired:
        raise ParserTimeoutError(
            f"Subprocess parser timed out and was terminated after {timeout_seconds}s."
        ) from None


def _extract_refresh_requirement(restrictions: tuple[str, ...]) -> str | None:
    for item in restrictions:
        lowered = item.lower()
        if "refresh" in lowered or "copy date" in lowered:
            return item
    return None


def build_permission_metadata(
    doc: MedicalDocumentMetadata,
    candidate_meta: CandidateMedicalDocument | None,
    policy: MedicalSourcePolicy,
) -> DocumentPermissionMetadata:
    """Derive explicit extraction permissions without conflating with ingestion approval."""
    if candidate_meta is not None:
        dl_ok, _, _ = assess_license_and_permissions(
            candidate_meta.license_evidence,
            candidate_meta.usage_permission,
            policy,
        )
        perm = candidate_meta.usage_permission
        lic = candidate_meta.license_evidence
        restrictions = tuple(dict.fromkeys((*lic.restrictions, *perm.restrictions)))
        extraction_ok = (
            lic.license_status in policy.allowed_license_statuses
            and bool(lic.license_reference)
            and perm.local_storage_permitted is True
            and perm.text_extraction_permitted is True
            and perm.download_permission_status == "VERIFIED_ALLOWED"
            and (not perm.attribution_required or bool(perm.attribution_text or lic.attribution_text))
        )
        return DocumentPermissionMetadata(
            license_status=lic.license_status,
            license_reference=lic.license_reference,
            attribution_required=perm.attribution_required,
            attribution_text=perm.attribution_text or lic.attribution_text,
            usage_restrictions=restrictions,
            refresh_requirements=_extract_refresh_requirement(restrictions),
            local_download_permitted=bool(perm.local_download_permitted and dl_ok),
            local_storage_permitted=bool(perm.local_storage_permitted),
            text_extraction_permitted=bool(perm.text_extraction_permitted),
            candidate_review_processing_permitted=extraction_ok,
            rag_processing_permitted=bool(perm.rag_processing_permitted),
            commercial_use_allowed=lic.commercial_use_allowed,
            ingestion_allowed=False,
            patient_facing_allowed=False,
        )

    # Fallback when operating against standalone registry test fixtures without candidate JSON
    extraction_ok = (
        doc.license_status in policy.allowed_license_statuses
        and bool(doc.license_reference)
        and doc.usage_permission_verified is True
    )
    return DocumentPermissionMetadata(
        license_status=doc.license_status,
        license_reference=doc.license_reference,
        attribution_required=True,
        attribution_text=f"Source: {doc.organization_id} - {doc.document_title}.",
        usage_restrictions=doc.limitations,
        refresh_requirements=_extract_refresh_requirement(doc.limitations),
        local_download_permitted=extraction_ok,
        local_storage_permitted=extraction_ok,
        text_extraction_permitted=extraction_ok,
        candidate_review_processing_permitted=extraction_ok,
        rag_processing_permitted=extraction_ok,
        commercial_use_allowed=None,
        ingestion_allowed=False,
        patient_facing_allowed=False,
    )


class MedicalDocumentExtractor:
    """Fail-closed single-document offline extractor."""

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
            else CollectionConfig(
                medical_kb_dir=self.registry_config.medical_kb_dir,
                source_registry_dir=self.registry_config.source_registry_dir,
            )
            if collection_config is None and registry_config is not None
            else CollectionConfig()
        )
        self.extraction_config = (
            extraction_config if extraction_config is not None else ExtractionConfig()
        )

    def _load_candidate_metadata(
        self,
        source_id: str,
    ) -> tuple[CandidateMedicalDocument | None, str | None]:
        meta_path = (
            self.extraction_config.metadata_dir / f"{source_id}.json"
        )
        if not meta_path.is_file():
            return None, None
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        candidate = CandidateMedicalDocument(
            discovery=raw["discovery"],
            license_evidence=raw["license_evidence"],
            usage_permission=raw["usage_permission"],
            source_authenticity_verified=raw.get("download_result", {}).get("status") == "DOWNLOADED",
            clinical_review_status=raw.get("clinical_review_status", "PENDING"),
            ingestion_allowed=raw.get("ingestion_allowed", False),
            patient_facing_allowed=raw.get("patient_facing_allowed", False),
        )
        content_type = raw.get("download_result", {}).get("content_type")
        return candidate, content_type

    def _load_manifest_and_blocked(
        self,
    ) -> tuple[CollectionManifest, set[str]]:
        cpath = self.extraction_config.collection_manifest_path
        if not cpath.is_file():
            raise DocumentExtractionBlockedError(
                f"Required collection_manifest.json is missing: {cpath}"
            )
        manifest = CollectionManifest.model_validate_json(
            cpath.read_text(encoding="utf-8")
        )
        blocked_ids: set[str] = {b.source_id for b in manifest.blocked_documents}
        bpath = self.collection_config.blocked_sources_path
        if bpath.is_file():
            bdata = json.loads(bpath.read_text(encoding="utf-8"))
            for item in bdata.get("blocked_sources", ()):
                if isinstance(item, dict) and isinstance(item.get("source_id"), str):
                    blocked_ids.add(item["source_id"])
        return manifest, blocked_ids

    def extract_document(
        self,
        source_id: str,
        *,
        require_manifest_membership: bool = True,
        min_prose_chars: int = 300,
    ) -> tuple[ExtractedDocument, ExtractionQualityResult]:
        """
        Verify permissions, SHA256 integrity, containment, parse file cleanly,
        and validate technical quality.

        Raises DocumentExtractionBlockedError or DocumentExtractionFailedError on refusal/error.
        """
        start = time.monotonic()

        try:
            resolve_candidate_review_path(
                source_id,
                candidate_review_dir=self.extraction_config.candidate_review_dir,
            )
        except ExtractionConfigError as error:
            raise DocumentExtractionBlockedError(str(error)) from None

        try:
            registry = MedicalSourceRegistry.load(self.registry_config)
        except SourceRegistryError as error:
            raise DocumentExtractionBlockedError(
                f"Medical source registry failed validation: {error}"
            ) from None

        manifest, blocked_ids = self._load_manifest_and_blocked()
        if source_id in blocked_ids:
            raise DocumentExtractionBlockedError(
                f"Source '{source_id}' is present in blocked_sources and cannot be extracted."
            )

        manifest_dl_by_id = {
            dl.source_id: dl for dl in manifest.downloaded_documents
        }
        if require_manifest_membership and source_id not in manifest_dl_by_id:
            raise DocumentExtractionBlockedError(
                f"Source '{source_id}' is not an authorized local download in collection_manifest.json."
            )

        try:
            doc = registry.get_document(source_id)
            org: MedicalSourceOrganization = registry.get_organization(doc.organization_id)
        except SourceRegistryError as error:
            raise DocumentExtractionBlockedError(str(error)) from None

        if (
            org.organization_status != "ACTIVE"
            or org.verification_status != "VERIFIED"
            or org.verification_date is None
        ):
            raise DocumentExtractionBlockedError(
                f"Organization '{org.organization_id}' is not verified and active."
            )

        if doc.document_status in ("REJECTED", "WITHDRAWN", "SUPERSEDED", "EXPIRED"):
            raise DocumentExtractionBlockedError(
                f"Document status '{doc.document_status}' is blocked from extraction."
            )
        if doc.clinical_review_status == "REJECTED":
            raise DocumentExtractionBlockedError(
                "Clinically rejected documents cannot be extracted."
            )
        if doc.document_type not in ("html", "pdf", "txt", "md"):
            raise DocumentExtractionBlockedError(
                f"Unsupported document_format '{doc.document_type}' for extraction."
            )

        candidate_meta, dl_content_type = self._load_candidate_metadata(source_id)
        permission = build_permission_metadata(doc, candidate_meta, registry.policy)
        if not permission.candidate_review_processing_permitted:
            raise DocumentExtractionBlockedError(
                f"Document '{source_id}' lacks verified text_extraction_permitted / copyright clearance."
            )

        # Verify file path containment & registry SHA256 + manifest SHA256 + byte magic signature
        if not doc.local_file_path or not doc.file_sha256:
            raise DocumentExtractionBlockedError(
                f"Document '{source_id}' is missing local_file_path or file_sha256."
            )

        manifest_dl = manifest_dl_by_id.get(source_id)
        if manifest_dl is not None:
            if manifest_dl.file_sha256 != doc.file_sha256:
                raise DocumentExtractionFailedError(
                    f"Registry SHA256 mismatches collection_manifest.json for '{source_id}'."
                )
            if not dl_content_type:
                dl_content_type = manifest_dl.content_type

        integrity = verify_document_integrity(
            source_id=source_id,
            local_file_path=doc.local_file_path,
            document_format=doc.document_type,
            expected_sha256=doc.file_sha256,
            content_type=dl_content_type,
            allowed_root=self.extraction_config.medical_kb_dir,
            max_document_bytes=self.extraction_config.max_input_file_bytes,
        )
        if not integrity.passed:
            raise DocumentExtractionFailedError(
                f"Raw file integrity verification failed for '{source_id}': "
                + "; ".join(integrity.reasons)
            )

        try:
            resolved_raw = resolve_safe_path(
                doc.local_file_path,
                allowed_root=self.extraction_config.medical_kb_dir,
                allow_absolute=False,
            )
            resolve_safe_path(
                resolved_raw,
                allowed_root=self.extraction_config.raw_dir,
                allow_absolute=True,
            )
        except SourceConfigError as error:
            raise DocumentExtractionBlockedError(
                f"Unsafe raw file path containment for '{source_id}': {error}"
            ) from None

        detected_format = _detect_actual_format_from_bytes(resolved_raw)
        if detected_format != doc.document_type:
            raise DocumentExtractionFailedError(
                f"Format mismatch for '{source_id}': metadata='{doc.document_type}', "
                f"actual_bytes='{detected_format}'."
            )

        # Parse strictly within configured timeout and bounds
        timeout = self.extraction_config.parsing_timeout_seconds
        page_count: int | None = None
        if doc.document_type == "html":
            method: ExtractionMethod = "html_beautifulsoup"
            try:
                parsed = _run_with_timeout(
                    lambda: extract_html_file(
                        resolved_raw,
                        source_id=source_id,
                        organization_id=doc.organization_id,
                        fallback_title=doc.document_title,
                        max_input_file_bytes=self.extraction_config.max_input_file_bytes,
                        max_content_blocks=self.extraction_config.max_content_blocks,
                        max_extracted_chars=self.extraction_config.max_extracted_chars,
                        timeout_seconds=timeout,
                    ),
                    timeout_seconds=timeout + 2.0,
                )
            except HtmlExtractionError as error:
                raise DocumentExtractionFailedError(str(error)) from None
        elif doc.document_type == "pdf":
            method = "pdf_pymupdf"
            try:
                parsed = _run_with_timeout(
                    lambda: extract_pdf_file(
                        resolved_raw,
                        source_id=source_id,
                        fallback_title=doc.document_title,
                        max_input_file_bytes=self.extraction_config.max_input_file_bytes,
                        max_pdf_pages=self.extraction_config.max_pdf_pages,
                        max_content_blocks=self.extraction_config.max_content_blocks,
                        max_extracted_chars=self.extraction_config.max_extracted_chars,
                        timeout_seconds=timeout,
                    ),
                    timeout_seconds=timeout + 2.0,
                )
                page_count = parsed.page_count
            except PdfExtractionError as error:
                raise DocumentExtractionFailedError(str(error)) from None
        else:
            method = "markdown_utf8" if doc.document_type == "md" else "text_utf8"
            try:
                parsed = _run_with_timeout(
                    lambda: extract_text_file(
                        resolved_raw,
                        source_id=source_id,
                        is_markdown=(doc.document_type == "md"),
                        fallback_title=doc.document_title,
                        max_input_file_bytes=self.extraction_config.max_input_file_bytes,
                        max_content_blocks=self.extraction_config.max_content_blocks,
                        max_extracted_chars=self.extraction_config.max_extracted_chars,
                    ),
                    timeout_seconds=timeout + 2.0,
                )
            except TextExtractionError as error:
                raise DocumentExtractionFailedError(str(error)) from None

        elapsed = time.monotonic() - start
        stat_dict = compute_block_statistics(
            parsed.content_blocks,
            raw_file_size_bytes=integrity.file_size_bytes,
            page_count=page_count,
            duration_seconds=elapsed,
            warning_count_meta=len(parsed.warnings),
        )
        stats = ExtractionStatistics(**stat_dict)

        effective_title = parsed.extracted_title or doc.document_title
        merged_limitations = tuple(
            dict.fromkeys((*doc.limitations, *permission.usage_restrictions))
        )

        # Preserve review state without ever marking APPROVED / ingestion_allowed=True
        review_status = (
            "IN_REVIEW" if doc.clinical_review_status == "IN_REVIEW" else "PENDING"
        )

        preliminary_doc = ExtractedDocument(
            schema_version=EXTRACTION_SCHEMA_VERSION,
            source_id=doc.source_id,
            organization_id=doc.organization_id,
            document_title=effective_title,
            source_url=doc.source_url,
            official_document_url=doc.official_document_url,
            publication_date=doc.publication_date,
            last_updated_date=doc.last_updated_date,
            document_version=doc.document_version,
            language=doc.language,
            medical_domains=doc.medical_domains,
            target_audience=doc.target_audience,
            geographic_scope=doc.geographic_scope,
            license_status=permission.license_status,
            license_reference=permission.license_reference,
            attribution_requirements=permission.attribution_text,
            usage_restrictions=permission.usage_restrictions,
            refresh_requirements=permission.refresh_requirements,
            raw_file_path=doc.local_file_path,
            raw_file_sha256=integrity.computed_sha256 or doc.file_sha256,
            extraction_timestamp=datetime.now(timezone.utc).isoformat(),
            extraction_method=method,
            parser_version=self.extraction_config.parser_version,
            document_format=doc.document_type,
            content_blocks=parsed.content_blocks,
            statistics=stats,
            extraction_quality_status="REVIEW_REQUIRED",
            extraction_warnings=parsed.warnings,
            limitations=merged_limitations,
            clinical_review_status=review_status,
            ingestion_allowed=False,
            patient_facing_allowed=False,
            clinical_use_allowed=False,
        )

        quality = validate_extracted_document(
            preliminary_doc,
            permission,
            registry.policy,
            config=self.extraction_config,
            expected_sha256=doc.file_sha256,
            content_type=dl_content_type,
            min_prose_chars=min_prose_chars,
        )

        final_stats = stats.model_copy(
            update={"extraction_warning_count": len(quality.warnings)}
        )
        final_doc = preliminary_doc.model_copy(
            update={
                "extraction_quality_status": quality.quality_status,
                "extraction_warnings": quality.warnings,
                "statistics": final_stats,
            }
        )
        final_quality = quality.model_copy(update={"statistics": final_stats})
        return final_doc, final_quality


def build_failure_result(
    *,
    source_id: str,
    organization_id: str,
    document_title: str,
    document_format: str,
    quality_status: str,
    reasons: tuple[str, ...],
    warnings: tuple[str, ...] = (),
) -> ExtractionFailureResult:
    """Create a structured blocked or failed extraction record."""
    fmt = document_format if document_format in ("pdf", "html", "txt", "md") else "html"
    qstat = "BLOCKED" if quality_status == "BLOCKED" else "FAILED"
    return ExtractionFailureResult(
        source_id=source_id,
        organization_id=organization_id,
        document_title=document_title,
        document_format=fmt,
        quality_status=qstat,
        reasons=reasons,
        warnings=warnings,
        recorded_at_utc=datetime.now(timezone.utc).isoformat(),
    )
