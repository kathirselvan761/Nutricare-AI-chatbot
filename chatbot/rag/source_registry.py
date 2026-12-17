"""
NutriCare AI - Medical Source Registry Loader and Query API.

Provides fail-closed, read-only loading, duplicate JSON key protection,
schema validation, lookup, filtering, and summary reporting for the
approved organizations, medical document registry, and source policy.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pydantic import ValidationError

from chatbot.rag.source_config import (
    SUPPORTED_DOCUMENT_FORMATS,
    SUPPORTED_LANGUAGES,
    SUPPORTED_MEDICAL_DOMAINS,
    SUPPORTED_SCHEMA_VERSIONS,
    SourceConfigError,
    SourceRegistryConfig,
    resolve_safe_path,
)
from chatbot.rag.source_schemas import (
    DocumentIngestionEligibility,
    MedicalDocumentMetadata,
    MedicalSourceOrganization,
    MedicalSourcePolicy,
    RegistrySummary,
    RegistryValidationResult,
)
from chatbot.rag.source_validator import (
    validate_registry_records,
)


class SourceRegistryError(RuntimeError):
    """Raised when loading or validating medical source registry files fails."""


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Object pairs hook that rejects duplicate keys inside JSON objects."""
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise SourceRegistryError(f"Duplicate JSON key detected: '{key}'")
        result[key] = value
    return result


def _load_json_object(
    file_path: Path,
    allowed_root: Path,
    max_bytes: int,
    label: str,
) -> dict[str, Any]:
    """Safely load, size-check, and parse a JSON object with duplicate-key protection."""
    try:
        resolved = resolve_safe_path(
            file_path,
            allowed_root=allowed_root,
            allow_absolute=True,
        )
    except SourceConfigError as error:
        raise SourceRegistryError(
            f"Unsafe path for {label}: {error}"
        ) from error

    if not resolved.is_file():
        raise SourceRegistryError(
            f"Required {label} file does not exist: {resolved}"
        )

    size = resolved.stat().st_size
    if size <= 0:
        raise SourceRegistryError(f"{label} file is empty.")
    if size > max_bytes:
        raise SourceRegistryError(
            f"{label} file size ({size} bytes) exceeds limit ({max_bytes} bytes)."
        )

    try:
        raw_text = resolved.read_text(encoding="utf-8")
        data = json.loads(
            raw_text,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except SourceRegistryError:
        raise
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise SourceRegistryError(
            f"Failed to parse {label} JSON: {error}"
        ) from error

    if not isinstance(data, dict):
        raise SourceRegistryError(f"{label} root must be a JSON object.")

    schema_version = data.get("schema_version")
    if (
        not isinstance(schema_version, str)
        or schema_version not in SUPPORTED_SCHEMA_VERSIONS
    ):
        raise SourceRegistryError(
            f"Unsupported or missing schema_version in {label}: {schema_version!r}"
        )

    return data


def _require_typed_flag(
    data: dict[str, Any],
    key: str,
    expected: bool,
    label: str,
) -> None:
    """Enforce exact boolean governance flags on registry root metadata."""
    if data.get(key) is not expected:
        raise SourceRegistryError(
            f"{label} flag '{key}' must be {expected!r}."
        )


class MedicalSourceRegistry:
    """Immutable, fail-closed, read-only registry for medical RAG governance."""

    def __init__(
        self,
        *,
        organizations: tuple[MedicalSourceOrganization, ...],
        documents: tuple[MedicalDocumentMetadata, ...],
        policy: MedicalSourcePolicy,
        schema_version: str,
        registry_purpose: str,
        config: SourceRegistryConfig,
        reference_date: date | None = None,
    ) -> None:
        self._config = config
        self._policy = policy
        self._schema_version = schema_version
        self._registry_purpose = registry_purpose
        self._organizations = tuple(organizations)
        self._documents = tuple(documents)

        self._org_by_id = MappingProxyType({
            org.organization_id: org for org in self._organizations
        })
        self._doc_by_id = MappingProxyType({
            doc.source_id: doc for doc in self._documents
        })

        validation = self.validate(reference_date=reference_date)
        if not validation.valid:
            raise SourceRegistryError(
                "Registry consistency validation failed: "
                + "; ".join(validation.errors)
            )
        self._initial_validation = validation

    @classmethod
    def load(
        cls,
        config: SourceRegistryConfig | None = None,
        *,
        reference_date: date | None = None,
    ) -> MedicalSourceRegistry:
        """Load and strictly validate organization, document, and policy files."""
        cfg = config if config is not None else SourceRegistryConfig()

        org_data = _load_json_object(
            cfg.organizations_path,
            cfg.source_registry_dir,
            cfg.max_registry_file_bytes,
            "organization registry",
        )
        doc_data = _load_json_object(
            cfg.document_registry_path,
            cfg.source_registry_dir,
            cfg.max_registry_file_bytes,
            "medical source registry",
        )
        policy_data = _load_json_object(
            cfg.policy_path,
            cfg.source_registry_dir,
            cfg.max_registry_file_bytes,
            "medical source policy",
        )

        # Verify expected root governance flags in organization and document files.
        _require_typed_flag(org_data, "automatic_document_approval", False, "organization registry")
        _require_typed_flag(org_data, "ingestion_granted_by_allowlist", False, "organization registry")
        _require_typed_flag(org_data, "clinical_use_allowed", False, "organization registry")
        _require_typed_flag(org_data, "patient_facing_allowed", False, "organization registry")

        restrictions = doc_data.get("default_ingestion_restrictions")
        if not isinstance(restrictions, dict):
            raise SourceRegistryError(
                "medical source registry missing default_ingestion_restrictions object."
            )
        _require_typed_flag(restrictions, "fail_closed", True, "document restrictions")
        _require_typed_flag(restrictions, "automatic_approval_allowed", False, "document restrictions")
        _require_typed_flag(restrictions, "patient_facing_allowed", False, "document restrictions")
        _require_typed_flag(restrictions, "clinical_use_allowed", False, "document restrictions")

        try:
            policy = MedicalSourcePolicy(**policy_data)
        except ValidationError as error:
            raise SourceRegistryError(
                f"Invalid medical source policy: {error}"
            ) from error

        raw_orgs = org_data.get("organizations")
        if not isinstance(raw_orgs, list):
            raise SourceRegistryError("organization registry 'organizations' must be a list.")

        organizations: list[MedicalSourceOrganization] = []
        for idx, item in enumerate(raw_orgs):
            if not isinstance(item, dict):
                raise SourceRegistryError(
                    f"Organization entry at index {idx} must be an object."
                )
            try:
                organizations.append(MedicalSourceOrganization(**item))
            except ValidationError as error:
                raise SourceRegistryError(
                    f"Invalid organization entry at index {idx}: {error}"
                ) from error

        raw_docs = doc_data.get("documents")
        if not isinstance(raw_docs, list):
            raise SourceRegistryError("medical source registry 'documents' must be a list.")

        documents: list[MedicalDocumentMetadata] = []
        for idx, item in enumerate(raw_docs):
            if not isinstance(item, dict):
                raise SourceRegistryError(
                    f"Document entry at index {idx} must be an object."
                )
            try:
                documents.append(MedicalDocumentMetadata(**item))
            except ValidationError as error:
                raise SourceRegistryError(
                    f"Invalid document entry at index {idx}: {error}"
                ) from error

        purpose = doc_data.get("registry_purpose")
        if not isinstance(purpose, str) or not purpose.strip():
            raise SourceRegistryError(
                "medical source registry 'registry_purpose' must be a non-empty string."
            )

        schema_versions = {
            org_data["schema_version"],
            doc_data["schema_version"],
            policy.schema_version,
        }
        if len(schema_versions) != 1:
            raise SourceRegistryError(
                f"Mismatched schema versions across registry files: {sorted(schema_versions)}"
            )

        return cls(
            organizations=tuple(organizations),
            documents=tuple(documents),
            policy=policy,
            schema_version=doc_data["schema_version"],
            registry_purpose=purpose.strip(),
            config=cfg,
            reference_date=reference_date,
        )

    @property
    def policy(self) -> MedicalSourcePolicy:
        return self._policy

    @property
    def schema_version(self) -> str:
        return self._schema_version

    @property
    def registry_purpose(self) -> str:
        return self._registry_purpose

    def validate(
        self,
        *,
        reference_date: date | None = None,
    ) -> RegistryValidationResult:
        """Validate all loaded registry records and compute eligibility decisions."""
        return validate_registry_records(
            self._organizations,
            self._documents,
            self._policy,
            schema_version=self._schema_version,
            allowed_root=self._config.medical_kb_dir,
            reference_date=reference_date,
        )

    def get_organization(self, organization_id: str) -> MedicalSourceOrganization:
        """Retrieve an organization record by exact ID."""
        if organization_id not in self._org_by_id:
            raise SourceRegistryError(
                f"Organization not found: {organization_id}"
            )
        return self._org_by_id[organization_id]

    def get_document(self, source_id: str) -> MedicalDocumentMetadata:
        """Retrieve a document record by exact source_id."""
        if source_id not in self._doc_by_id:
            raise SourceRegistryError(
                f"Document not found: {source_id}"
            )
        return self._doc_by_id[source_id]

    def list_organizations(self) -> tuple[MedicalSourceOrganization, ...]:
        """Return all registered organizations as an immutable tuple."""
        return self._organizations

    def list_documents(self) -> tuple[MedicalDocumentMetadata, ...]:
        """Return all registered documents as an immutable tuple."""
        return self._documents

    def filter_documents_by_domain(
        self,
        domain: str,
    ) -> tuple[MedicalDocumentMetadata, ...]:
        """Return documents classified under the requested medical domain."""
        if domain not in SUPPORTED_MEDICAL_DOMAINS:
            raise SourceRegistryError(f"Unsupported medical domain: {domain}")
        return tuple(
            doc for doc in self._documents if domain in doc.medical_domains
        )

    def filter_documents_by_language(
        self,
        language: str,
    ) -> tuple[MedicalDocumentMetadata, ...]:
        """Return documents written in the requested supported language."""
        if language not in SUPPORTED_LANGUAGES:
            raise SourceRegistryError(f"Unsupported language: {language}")
        return tuple(doc for doc in self._documents if doc.language == language)

    def filter_documents_by_organization(
        self,
        organization_id: str,
    ) -> tuple[MedicalDocumentMetadata, ...]:
        """Return documents published by the specified organization."""
        if organization_id not in self._org_by_id:
            raise SourceRegistryError(
                f"Organization not found: {organization_id}"
            )
        return tuple(
            doc
            for doc in self._documents
            if doc.organization_id == organization_id
        )

    def list_pending_documents(self) -> tuple[MedicalDocumentMetadata, ...]:
        """Return candidate or pending documents awaiting verification/review."""
        return tuple(
            doc
            for doc in self._documents
            if doc.document_status in ("CANDIDATE", "PENDING")
        )

    def list_rejected_documents(self) -> tuple[MedicalDocumentMetadata, ...]:
        """Return documents marked REJECTED."""
        return tuple(
            doc for doc in self._documents if doc.document_status == "REJECTED"
        )

    def get_document_eligibility(
        self,
        source_id: str,
        *,
        reference_date: date | None = None,
    ) -> DocumentIngestionEligibility:
        """Return the computed eligibility decision for one registered document."""
        self.get_document(source_id)
        validation = self.validate(reference_date=reference_date)
        for eligibility in validation.eligibilities:
            if eligibility.source_id == source_id:
                return eligibility
        raise SourceRegistryError(f"Eligibility missing for {source_id}")

    def get_missing_requirements(
        self,
        source_id: str,
        *,
        reference_date: date | None = None,
    ) -> tuple[str, ...]:
        """Report missing verification or approval requirements for a document."""
        return self.get_document_eligibility(
            source_id,
            reference_date=reference_date,
        ).reasons

    def list_eligible_documents(
        self,
        *,
        reference_date: date | None = None,
    ) -> tuple[MedicalDocumentMetadata, ...]:
        """Return only documents passing all fail-closed eligibility checks."""
        validation = self.validate(reference_date=reference_date)
        eligible_ids = {
            item.source_id
            for item in validation.eligibilities
            if item.eligible
        }
        return tuple(
            doc for doc in self._documents if doc.source_id in eligible_ids
        )

    def get_summary(
        self,
        *,
        reference_date: date | None = None,
    ) -> RegistrySummary:
        """Build an immutable summary of registry coverage and safety state."""
        eligible_docs = self.list_eligible_documents(
            reference_date=reference_date
        )
        available_domains = tuple(
            domain
            for domain in SUPPORTED_MEDICAL_DOMAINS
            if any(domain in doc.medical_domains for doc in eligible_docs)
        )
        verified_orgs = sum(
            1
            for org in self._organizations
            if org.verification_status == "VERIFIED"
            and org.organization_status == "ACTIVE"
        )
        pending_orgs = sum(
            1
            for org in self._organizations
            if org.verification_status == "PENDING"
        )
        pending_docs = len(self.list_pending_documents())
        rejected_docs = len(self.list_rejected_documents())
        withdrawn_docs = sum(
            1 for doc in self._documents if doc.document_status == "WITHDRAWN"
        )

        return RegistrySummary(
            schema_version=self._schema_version,
            registry_purpose=self._registry_purpose,
            total_organizations=len(self._organizations),
            verified_organizations=verified_orgs,
            pending_organizations=pending_orgs,
            total_documents=len(self._documents),
            eligible_documents=len(eligible_docs),
            pending_documents=pending_docs,
            rejected_documents=rejected_docs,
            withdrawn_documents=withdrawn_docs,
            supported_languages=SUPPORTED_LANGUAGES,
            supported_document_formats=SUPPORTED_DOCUMENT_FORMATS,
            supported_medical_domains=SUPPORTED_MEDICAL_DOMAINS,
            available_domains_with_eligible_docs=available_domains,
        )
