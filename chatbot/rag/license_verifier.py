"""
NutriCare AI - Copyright, License, and Usage Permission Verifier.

Evaluates documented copyright and reuse terms separately for local download/storage
and downstream RAG processing (text extraction, embedding, indexing). Never assumes
public accessibility or government origin grants RAG reuse permission.
"""

from __future__ import annotations

from chatbot.rag.collection_schemas import (
    CandidateMedicalDocument,
    DownloadEligibility,
    LicenseVerificationEvidence,
    UsagePermissionAssessment,
)
from chatbot.rag.source_schemas import (
    MedicalSourceOrganization,
    MedicalSourcePolicy,
)
from chatbot.rag.source_validator import (
    SourceValidationError,
    validate_source_url,
)


def assess_license_and_permissions(
    evidence: LicenseVerificationEvidence,
    permission: UsagePermissionAssessment,
    policy: MedicalSourcePolicy,
) -> tuple[bool, bool, tuple[str, ...]]:
    """
    Evaluate download permission and RAG processing permission separately.

    Returns (download_permitted, rag_permitted, blocking_or_missing_reasons).
    """
    reasons: list[str] = []

    if evidence.source_id != permission.source_id:
        reasons.append("source_id mismatch between license evidence and usage permission.")

    license_ok = evidence.license_status in policy.allowed_license_statuses
    if not license_ok:
        reasons.append(
            f"License status '{evidence.license_status}' is not approved for local download/RAG."
        )

    if not evidence.license_reference:
        license_ok = False
        reasons.append("license_reference is missing.")
    if not evidence.license_evidence_url:
        license_ok = False
        reasons.append("license_evidence_url is missing.")
    if evidence.verified_date is None:
        license_ok = False
        reasons.append("license verified_date is missing.")

    attr_ok = True
    if permission.attribution_required:
        if not (permission.attribution_text or evidence.attribution_text):
            attr_ok = False
            reasons.append("Required attribution_text is missing.")

    download_ok = (
        license_ok
        and attr_ok
        and permission.download_permission_status == "VERIFIED_ALLOWED"
        and permission.local_download_permitted is True
        and permission.local_storage_permitted is True
    )
    if not download_ok:
        if permission.local_download_permitted is not True:
            reasons.append("local_download_permitted is not True.")
        if permission.local_storage_permitted is not True:
            reasons.append("local_storage_permitted is not True.")
        if permission.download_permission_status != "VERIFIED_ALLOWED":
            reasons.append(
                f"download_permission_status is '{permission.download_permission_status}'."
            )

    rag_ok = (
        license_ok
        and attr_ok
        and permission.rag_permission_status == "VERIFIED_ALLOWED"
        and permission.text_extraction_permitted is True
        and permission.indexing_embedding_permitted is True
        and permission.rag_processing_permitted is True
    )
    if not rag_ok:
        if permission.text_extraction_permitted is not True:
            reasons.append("text_extraction_permitted is not confirmed.")
        if permission.indexing_embedding_permitted is not True:
            reasons.append("indexing_embedding_permitted is not confirmed.")
        if permission.rag_processing_permitted is not True:
            reasons.append("rag_processing_permitted is not confirmed.")
        if permission.rag_permission_status != "VERIFIED_ALLOWED":
            reasons.append(
                f"rag_permission_status is '{permission.rag_permission_status}'."
            )

    for missing in permission.missing_permissions:
        reasons.append(f"Missing permission: {missing}")

    return download_ok, rag_ok, tuple(dict.fromkeys(reasons))


def evaluate_download_eligibility(
    candidate: CandidateMedicalDocument,
    organization: MedicalSourceOrganization | None,
    policy: MedicalSourcePolicy,
) -> DownloadEligibility:
    """
    Determine fail-closed whether a discovered candidate may be securely downloaded.

    Download eligibility requires:
    1. Organization is verified and active.
    2. Candidate source_url and official_document_url pass HTTPS + org domain checks.
    3. License evidence URL (when present) passes HTTPS check.
    4. Document copyright/license and local download+storage permission are verified.
    """
    reasons: list[str] = []
    discovery = candidate.discovery

    org_ok = (
        organization is not None
        and organization.organization_status == "ACTIVE"
        and organization.verification_status == "VERIFIED"
        and organization.verification_date is not None
    )
    if not org_ok:
        reasons.append(
            f"Organization '{discovery.organization_id}' is not verified and active."
        )

    urls_ok = False
    if organization is not None:
        urls_ok = True
        for field_name, url_val in (
            ("source_url", discovery.source_url),
            ("official_document_url", discovery.official_document_url),
        ):
            try:
                validate_source_url(
                    url_val,
                    allowed_domains=organization.allowed_domains,
                    field_name=field_name,
                )
            except SourceValidationError as error:
                urls_ok = False
                reasons.append(str(error))

        if candidate.license_evidence.license_evidence_url is not None:
            try:
                validate_source_url(
                    candidate.license_evidence.license_evidence_url,
                    field_name="license_evidence_url",
                )
            except SourceValidationError as error:
                urls_ok = False
                reasons.append(str(error))
    else:
        reasons.append("Cannot validate URLs without organization record.")

    download_perm_ok, _, perm_reasons = assess_license_and_permissions(
        candidate.license_evidence,
        candidate.usage_permission,
        policy,
    )
    if not download_perm_ok:
        # Include download/license blocking reasons (RAG-only reasons are non-blocking for download,
        # though recorded separately in permission assessment).
        download_blockers = [
            r
            for r in perm_reasons
            if not (
                r.startswith("text_extraction_permitted")
                or r.startswith("indexing_embedding_permitted")
                or r.startswith("rag_processing_permitted")
                or r.startswith("rag_permission_status")
            )
        ]
        reasons.extend(download_blockers or perm_reasons)

    checks = (
        ("organization_verified", org_ok),
        ("official_https_urls_valid", urls_ok),
        ("download_permission_verified", download_perm_ok),
    )
    eligible = all(flag for _, flag in checks)
    return DownloadEligibility(
        source_id=discovery.source_id,
        eligible=eligible,
        download_allowed=eligible,
        checks=checks,
        reasons=() if eligible else tuple(dict.fromkeys(reasons)),
    )
