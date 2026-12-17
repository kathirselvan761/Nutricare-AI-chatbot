"""
NutriCare AI - Official Medical Organization Verifier.

Evaluates organization publisher identity strictly from documented official
evidence URLs on the organization's own domain/subdomains. Never verifies an
organization based solely on HTTP 200 status and never approves documents.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import urlsplit

from chatbot.rag.collection_schemas import OrganizationVerificationEvidence
from chatbot.rag.source_config import (
    APPROVED_ORGANIZATIONS_PATH,
    REGISTRY_SCHEMA_VERSION,
)
from chatbot.rag.source_schemas import MedicalSourceOrganization
from chatbot.rag.source_validator import (
    SourceValidationError,
    validate_source_url,
)


class OrganizationVerificationError(ValueError):
    """Raised when organization verification evidence is structurally invalid."""


def verify_organization_with_evidence(
    organization: MedicalSourceOrganization,
    evidence: OrganizationVerificationEvidence,
) -> tuple[MedicalSourceOrganization, OrganizationVerificationEvidence]:
    """
    Evaluate an organization against its verification evidence.

    Returns an updated (organization, evidence) pair. If evidence is incomplete,
    pending, rejected, or outside the organization's own official domain, the
    organization remains CANDIDATE / PENDING (or REJECTED if explicitly rejected).
    """
    if evidence.organization_id != organization.organization_id:
        raise OrganizationVerificationError(
            "Evidence organization_id does not match organization record."
        )

    site_host = (urlsplit(organization.official_website).hostname or "").lower()
    if (
        site_host != evidence.official_hostname
        and site_host not in evidence.verified_subdomains
    ):
        raise OrganizationVerificationError(
            "Evidence official_hostname does not match organization official_website."
        )

    permitted_hosts = tuple(
        dict.fromkeys((evidence.official_hostname, *evidence.verified_subdomains))
    )
    for host in permitted_hosts:
        if host not in organization.allowed_domains:
            raise OrganizationVerificationError(
                f"Evidence host '{host}' is not present in organization allowed_domains."
            )

    # All evidence URLs must reside on the organization's own verified domains.
    for ev_url in evidence.evidence_urls:
        try:
            validate_source_url(
                ev_url,
                allowed_domains=permitted_hosts,
                field_name="evidence_url",
            )
        except SourceValidationError as error:
            raise OrganizationVerificationError(
                f"Invalid evidence URL '{ev_url}': {error}"
            ) from None

    if evidence.verification_status == "REJECTED":
        updated_org = organization.model_copy(
            update={
                "organization_status": "REJECTED",
                "verification_status": "REJECTED",
                "verification_date": evidence.verification_date,
                "verification_notes": evidence.notes
                or "Organization verification rejected.",
            }
        )
        return updated_org, evidence

    if (
        evidence.verification_status != "VERIFIED"
        or not evidence.publisher_identity_verified
        or not evidence.evidence_urls
        or evidence.verification_date is None
    ):
        pending_org = organization.model_copy(
            update={
                "organization_status": "CANDIDATE",
                "verification_status": "PENDING",
                "verification_date": None,
                "verification_notes": evidence.notes
                or organization.verification_notes,
            }
        )
        return pending_org, evidence

    verified_org = organization.model_copy(
        update={
            "organization_status": "ACTIVE",
            "verification_status": "VERIFIED",
            "verification_date": evidence.verification_date,
            "verification_notes": evidence.notes
            or "Official publisher identity verified from documented official evidence.",
        }
    )
    return verified_org, evidence


def _atomic_write_json(path: Path, payload: dict) -> None:
    """Write JSON atomically via temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=4, ensure_ascii=False)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.stem}_",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(raw)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def save_organization_verification_results(
    organizations: Sequence[MedicalSourceOrganization],
    evidences: Sequence[OrganizationVerificationEvidence],
    *,
    organizations_path: Path = APPROVED_ORGANIZATIONS_PATH,
    evidence_path: Path,
    backup_path: Path | None = None,
) -> None:
    """Persist verified organization records and evidence while preserving backups."""
    if backup_path is not None and organizations_path.is_file():
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        backup_path.write_text(
            organizations_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )

    org_payload = {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "registry_type": "proposed_medical_organizations",
        "description": (
            "Official medical and nutrition source organizations for NutriCare AI. "
            "Organization verification does NOT verify individual documents, grant "
            "copyright permission, or authorize automatic document ingestion."
        ),
        "automatic_document_approval": False,
        "ingestion_granted_by_allowlist": False,
        "clinical_use_allowed": False,
        "patient_facing_allowed": False,
        "organizations": [
            org.model_dump(mode="json") for org in organizations
        ],
    }

    evidence_payload = {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "automatic_document_approval": False,
        "clinical_use_allowed": False,
        "patient_facing_allowed": False,
        "total_organizations": len(evidences),
        "verified_organizations": sum(
            1 for item in evidences if item.verification_status == "VERIFIED"
        ),
        "pending_organizations": sum(
            1 for item in evidences if item.verification_status == "PENDING"
        ),
        "evidences": [item.model_dump(mode="json") for item in evidences],
    }

    _atomic_write_json(evidence_path, evidence_payload)
    _atomic_write_json(organizations_path, org_payload)
