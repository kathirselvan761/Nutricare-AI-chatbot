"""
NutriCare AI - Medical Document Collector Orchestrator.

Coordinates organization verification checks, discovery validation, separate
download and RAG permission verification, secure HTTPS downloading, file
integrity checking, idempotent candidate registration, manifest creation,
and clinical review queue preparation.

Never sets clinical_review_status='APPROVED', ingestion_allowed=True, or
patient_facing_allowed=True.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from chatbot.rag.collection_config import CollectionConfig
from chatbot.rag.collection_schemas import (
    BlockedCategory,
    BlockedSourceEntry,
    CandidateMedicalDocument,
    ClinicalReviewQueueEntry,
    CollectionManifest,
    CollectionSummary,
    SecureDownloadResult,
)
from chatbot.rag.document_discovery import (
    DiscoveryValidationError,
    discovery_to_pending_registry_record,
    save_discovery_manifest,
    validate_discovery_candidate,
)
from chatbot.rag.document_integrity import verify_document_integrity
from chatbot.rag.license_verifier import (
    assess_license_and_permissions,
    evaluate_download_eligibility,
)
from chatbot.rag.organization_verifier import _atomic_write_json
from chatbot.rag.secure_downloader import SecureDownloader
from chatbot.rag.source_config import (
    REGISTRY_SCHEMA_VERSION,
    SUPPORTED_MEDICAL_DOMAINS,
    SourceRegistryConfig,
)
from chatbot.rag.source_registry import (
    MedicalSourceRegistry,
    SourceRegistryError,
)
from chatbot.rag.source_schemas import MedicalDocumentMetadata


class DocumentCollectionError(RuntimeError):
    """Raised when atomic collection updates fail safely."""


def _categorize_block_reason(reasons: Sequence[str]) -> BlockedCategory:
    joined = " ".join(reasons).lower()
    if "not verified and active" in joined or "unknown organization" in joined:
        return "UNVERIFIED_ORG"
    if "not approved for local download" in joined or "license" in joined:
        if "unknown" in joined or "missing" in joined:
            return "UNRESOLVED_LICENSE"
        return "RESTRICTED_LICENSE"
    if "url" in joined or "domain" in joined or "ssrf" in joined or "redirect" in joined:
        return "UNSAFE_URL"
    if "integrity" in joined or "sha256" in joined or "signature" in joined:
        return "INTEGRITY_FAILED"
    if "limit" in joined or "maximum" in joined:
        return "LIMIT_REACHED"
    return "DOWNLOAD_FAILED"


class MedicalDocumentCollector:
    """Idempotent, fail-closed medical document collector."""

    def __init__(
        self,
        *,
        registry_config: SourceRegistryConfig | None = None,
        collection_config: CollectionConfig | None = None,
        downloader: SecureDownloader | None = None,
    ) -> None:
        self.registry_config = (
            registry_config if registry_config is not None else SourceRegistryConfig()
        )
        self.collection_config = (
            collection_config
            if collection_config is not None
            else CollectionConfig()
        )
        self.downloader = (
            downloader
            if downloader is not None
            else SecureDownloader(self.collection_config)
        )

    def collect(
        self,
        candidates: Sequence[CandidateMedicalDocument],
        *,
        live_network_enabled: bool = False,
    ) -> CollectionManifest:
        """
        Execute controlled, idempotent candidate collection and registration.

        Only downloads when `live_network_enabled=True` (or mocked transport
        downloader is injected) AND all organization, URL, license, and limit
        gates succeed. Always registers documents strictly as pending review.
        """
        registry = MedicalSourceRegistry.load(self.registry_config)
        orgs_by_id = {
            org.organization_id: org for org in registry.list_organizations()
        }
        existing_docs_by_id = {
            doc.source_id: doc for doc in registry.list_documents()
        }
        seen_hashes: set[str] = {
            doc.file_sha256 for doc in existing_docs_by_id.values() if doc.file_sha256
        }

        now_utc = datetime.now(timezone.utc).isoformat()
        downloaded_results: list[SecureDownloadResult] = []
        blocked_entries: list[BlockedSourceEntry] = []
        review_queue: list[ClinicalReviewQueueEntry] = []
        new_registry_docs: dict[str, MedicalDocumentMetadata] = dict(
            existing_docs_by_id
        )
        valid_discoveries = []

        downloaded_count = 0
        downloaded_bytes = 0
        download_perm_verified_count = 0
        rag_perm_verified_count = 0
        unknown_license_count = 0

        for candidate in candidates:
            disc = candidate.discovery
            org = orgs_by_id.get(disc.organization_id)

            try:
                validate_discovery_candidate(disc, orgs_by_id)
                valid_discoveries.append(disc)
            except DiscoveryValidationError as error:
                blocked_entries.append(
                    BlockedSourceEntry(
                        source_id=disc.source_id,
                        organization_id=disc.organization_id,
                        document_title=disc.document_title,
                        source_url=disc.source_url,
                        reason_category="UNVERIFIED_ORG"
                        if org is None
                        else "MISSING_METADATA",
                        reasons=(str(error),),
                        blocked_at_utc=now_utc,
                    )
                )
                continue

            if candidate.license_evidence.license_status == "UNKNOWN":
                unknown_license_count += 1

            dl_ok, rag_ok, _ = assess_license_and_permissions(
                candidate.license_evidence,
                candidate.usage_permission,
                registry.policy,
            )
            if dl_ok:
                download_perm_verified_count += 1
            if rag_ok:
                rag_perm_verified_count += 1

            # Idempotent handling for already registered source_id.
            if disc.source_id in new_registry_docs:
                existing_doc = new_registry_docs[disc.source_id]
                if existing_doc.local_file_path and existing_doc.file_sha256:
                    review_queue.append(
                        self._build_queue_entry(
                            candidate,
                            existing_doc.local_file_path,
                            existing_doc.file_sha256,
                            now_utc,
                        )
                    )
                continue

            eligibility = evaluate_download_eligibility(
                candidate,
                org,
                registry.policy,
            )
            if not eligibility.eligible:
                blocked_entries.append(
                    BlockedSourceEntry(
                        source_id=disc.source_id,
                        organization_id=disc.organization_id,
                        document_title=disc.document_title,
                        source_url=disc.source_url,
                        reason_category=_categorize_block_reason(eligibility.reasons),
                        reasons=eligibility.reasons,
                        blocked_at_utc=now_utc,
                    )
                )
                continue

            if not live_network_enabled:
                blocked_entries.append(
                    BlockedSourceEntry(
                        source_id=disc.source_id,
                        organization_id=disc.organization_id,
                        document_title=disc.document_title,
                        source_url=disc.source_url,
                        reason_category="DOWNLOAD_FAILED",
                        reasons=("Live network downloads are disabled in offline mode.",),
                        blocked_at_utc=now_utc,
                    )
                )
                continue

            assert org is not None
            dl_result = self.downloader.download_document(
                source_id=disc.source_id,
                source_url=disc.source_url,
                document_format=disc.document_type,
                allowed_domains=org.allowed_domains,
                current_download_count=downloaded_count,
                current_collection_bytes=downloaded_bytes,
            )

            if dl_result.status not in ("DOWNLOADED", "SKIPPED_EXISTS") or not dl_result.local_file_path:
                blocked_entries.append(
                    BlockedSourceEntry(
                        source_id=disc.source_id,
                        organization_id=disc.organization_id,
                        document_title=disc.document_title,
                        source_url=disc.source_url,
                        reason_category=_categorize_block_reason(
                            (dl_result.error_reason or "Download failed.",)
                        ),
                        reasons=(dl_result.error_reason or "Download failed.",),
                        blocked_at_utc=now_utc,
                    )
                )
                continue

            integrity = verify_document_integrity(
                source_id=disc.source_id,
                local_file_path=dl_result.local_file_path,
                document_format=disc.document_type,
                expected_sha256=dl_result.file_sha256,
                content_type=dl_result.content_type,
                allowed_root=self.collection_config.medical_kb_dir,
                max_document_bytes=self.collection_config.max_document_bytes,
                seen_hashes=seen_hashes,
                seen_source_ids=new_registry_docs.keys(),
            )
            if not integrity.passed or not integrity.computed_sha256:
                if dl_result.status == "DOWNLOADED":
                    failed_path = (
                        self.collection_config.medical_kb_dir
                        / dl_result.local_file_path
                    )
                    if failed_path.is_file():
                        failed_path.unlink(missing_ok=True)
                blocked_entries.append(
                    BlockedSourceEntry(
                        source_id=disc.source_id,
                        organization_id=disc.organization_id,
                        document_title=disc.document_title,
                        source_url=disc.source_url,
                        reason_category="INTEGRITY_FAILED",
                        reasons=integrity.reasons,
                        blocked_at_utc=now_utc,
                    )
                )
                continue

            if dl_result.status == "DOWNLOADED":
                downloaded_count += 1
                downloaded_bytes += integrity.file_size_bytes
            downloaded_results.append(dl_result)
            seen_hashes.add(integrity.computed_sha256)

            reg_record = discovery_to_pending_registry_record(
                disc,
                candidate.license_evidence,
                candidate.usage_permission,
                source_authenticity_verified=candidate.source_authenticity_verified,
                local_file_path=dl_result.local_file_path,
                file_sha256=integrity.computed_sha256,
                document_status="PENDING",
            )
            new_registry_docs[reg_record.source_id] = reg_record
            self._save_candidate_metadata_file(
                candidate,
                dl_result,
                integrity.computed_sha256,
            )
            review_queue.append(
                self._build_queue_entry(
                    candidate,
                    dl_result.local_file_path,
                    integrity.computed_sha256,
                    now_utc,
                )
            )

        # Persist updated document registry atomically with rollback on validation failure.
        ordered_docs = list(new_registry_docs.values())
        self._atomic_update_document_registry(ordered_docs)

        # Reload registry to compute ground-truth counts (guaranteed 0 eligible docs).
        updated_registry = MedicalSourceRegistry.load(self.registry_config)
        reg_summary = updated_registry.get_summary()
        all_docs = updated_registry.list_documents()

        represented_domains = tuple(
            domain
            for domain in SUPPORTED_MEDICAL_DOMAINS
            if any(domain in d.medical_domains for d in valid_discoveries)
        )
        missing_domains = tuple(
            domain
            for domain in SUPPORTED_MEDICAL_DOMAINS
            if domain not in represented_domains
        )

        summary = CollectionSummary(
            total_organizations=reg_summary.total_organizations,
            verified_organizations=reg_summary.verified_organizations,
            pending_organizations=reg_summary.pending_organizations,
            discovered_documents=len(valid_discoveries),
            downloaded_documents=len(downloaded_results),
            blocked_documents=len(blocked_entries),
            registered_documents=len(all_docs),
            eligible_documents=reg_summary.eligible_documents,
            english_documents=sum(1 for d in all_docs if d.language == "en"),
            tamil_documents=sum(1 for d in all_docs if d.language == "ta"),
            represented_domains=represented_domains,
            domains_with_eligible_docs=reg_summary.available_domains_with_eligible_docs,
            missing_domains=missing_domains,
            download_permissions_verified=download_perm_verified_count,
            rag_permissions_verified=rag_perm_verified_count,
            unknown_licenses=unknown_license_count,
            pending_clinical_reviews=sum(
                1 for d in all_docs if d.clinical_review_status == "PENDING"
            ),
            approved_clinical_reviews=sum(
                1 for d in all_docs if d.clinical_review_status == "APPROVED"
            ),
            total_downloaded_bytes=downloaded_bytes,
        )

        manifest = CollectionManifest(
            schema_version=REGISTRY_SCHEMA_VERSION,
            generated_at_utc=now_utc,
            collection_mode=(
                "LIVE_OFFICIAL_COLLECTION"
                if live_network_enabled
                else "OFFLINE_GOVERNED_COLLECTION"
            ),
            live_network_downloads_enabled=live_network_enabled,
            summary=summary,
            downloaded_documents=tuple(downloaded_results),
            blocked_documents=tuple(blocked_entries),
            clinical_review_queue=tuple(review_queue),
        )

        save_discovery_manifest(
            valid_discoveries,
            self.collection_config.discovery_manifest_path,
        )
        _atomic_write_json(
            self.collection_config.collection_manifest_path,
            manifest.model_dump(mode="json"),
        )
        _atomic_write_json(
            self.collection_config.clinical_review_queue_path,
            {
                "schema_version": REGISTRY_SCHEMA_VERSION,
                "generated_at_utc": now_utc,
                "automatic_approval_allowed": False,
                "clinical_use_allowed": False,
                "patient_facing_allowed": False,
                "total_pending_reviews": len(review_queue),
                "queue": [entry.model_dump(mode="json") for entry in review_queue],
            },
        )
        _atomic_write_json(
            self.collection_config.blocked_sources_path,
            {
                "schema_version": REGISTRY_SCHEMA_VERSION,
                "generated_at_utc": now_utc,
                "total_blocked": len(blocked_entries),
                "blocked_sources": [
                    entry.model_dump(mode="json") for entry in blocked_entries
                ],
            },
        )

        return manifest

    def _build_queue_entry(
        self,
        candidate: CandidateMedicalDocument,
        local_file_path: str,
        file_sha256: str,
        queued_at_utc: str,
    ) -> ClinicalReviewQueueEntry:
        disc = candidate.discovery
        return ClinicalReviewQueueEntry(
            source_id=disc.source_id,
            organization_id=disc.organization_id,
            document_title=disc.document_title,
            local_file_path=local_file_path,
            file_sha256=file_sha256,
            language=disc.language,
            medical_domains=disc.medical_domains,
            license_status=candidate.license_evidence.license_status,
            license_reference=candidate.license_evidence.license_reference or "UNSPECIFIED",
            download_permission_status=candidate.usage_permission.download_permission_status,
            rag_permission_status=candidate.usage_permission.rag_permission_status,
            queued_at_utc=queued_at_utc,
            review_checklist=(
                "Verify publisher authenticity and edition currency.",
                "Verify clinical accuracy and Indian dietary/NCD applicability.",
                "Verify RAG processing and citation attribution terms.",
                "Assign qualified human reviewer identity and expiration date.",
            ),
            limitations=disc.known_limitations,
        )

    def _save_candidate_metadata_file(
        self,
        candidate: CandidateMedicalDocument,
        dl_result: SecureDownloadResult,
        sha256_digest: str,
    ) -> None:
        self.collection_config.metadata_dir.mkdir(parents=True, exist_ok=True)
        meta_path = (
            self.collection_config.metadata_dir
            / f"{candidate.discovery.source_id}.json"
        )
        payload = {
            "schema_version": REGISTRY_SCHEMA_VERSION,
            "source_id": candidate.discovery.source_id,
            "discovery": candidate.discovery.model_dump(mode="json"),
            "license_evidence": candidate.license_evidence.model_dump(mode="json"),
            "usage_permission": candidate.usage_permission.model_dump(mode="json"),
            "download_result": dl_result.model_dump(mode="json"),
            "verified_file_sha256": sha256_digest,
            "clinical_review_status": "PENDING",
            "ingestion_allowed": False,
            "patient_facing_allowed": False,
        }
        _atomic_write_json(meta_path, payload)

    def _atomic_update_document_registry(
        self,
        documents: Sequence[MedicalDocumentMetadata],
    ) -> None:
        doc_path = self.registry_config.document_registry_path
        existing_raw = doc_path.read_text(encoding="utf-8")
        existing_data = json.loads(existing_raw)

        backup_path = doc_path.with_suffix(".json.bak")
        shutil.copy2(doc_path, backup_path)

        updated_data = dict(existing_data)
        updated_data["documents"] = [
            doc.model_dump(mode="json") for doc in documents
        ]

        try:
            _atomic_write_json(doc_path, updated_data)
            MedicalSourceRegistry.load(self.registry_config)
        except (SourceRegistryError, OSError, ValueError) as error:
            shutil.copy2(backup_path, doc_path)
            raise DocumentCollectionError(
                f"Registry update failed validation and was rolled back: {error}"
            ) from error
        finally:
            if backup_path.exists():
                backup_path.unlink(missing_ok=True)
