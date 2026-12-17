"""
NutriCare AI - Extraction Quality Validator.

Validates extracted structured medical documents against provenance, integrity,
permission preservation, structural integrity, boilerplate contamination, and
fail-closed clinical safety invariants.

Assigns explicit technical statuses:
- PASS: Technical extraction checks passed (does NOT grant clinical approval).
- REVIEW_REQUIRED: Content extracted with technical/metadata alerts to review.
- FAILED: Technical extraction invalid, corrupted, empty, or unsafe.
- BLOCKED: Refused prior to extraction due to missing permissions or policy.
"""

from __future__ import annotations

import hmac
from collections import Counter

from chatbot.rag.collection_config import (
    ALLOWED_CONTENT_TYPES,
)
from chatbot.rag.extraction_config import (
    ExtractionConfig,
    SUPPORTED_EXTRACTION_FORMATS,
    SUPPORTED_EXTRACTION_LANGUAGES,
)
from chatbot.rag.extraction_schemas import (
    DocumentPermissionMetadata,
    ExtractedDocument,
    ExtractionQualityResult,
    ExtractionQualityStatus,
    TableBlock,
)
from chatbot.rag.source_schemas import MedicalSourcePolicy
from chatbot.rag.source_validator import validate_sha256_format, SourceValidationError


_BOILERPLATE_PHRASES = (
    "skip to main content",
    "accept all cookies",
    "manage cookie preferences",
    "subscribe to our newsletter",
    "sign up for email updates",
    "follow us on facebook",
    "share this page on",
    "javascript must be enabled",
)


def validate_extracted_document(
    document: ExtractedDocument,
    permission: DocumentPermissionMetadata,
    policy: MedicalSourcePolicy,
    *,
    config: ExtractionConfig | None = None,
    expected_sha256: str | None = None,
    content_type: str | None = None,
    expected_warning_cues: tuple[str, ...] = (),
    min_prose_chars: int = 300,
) -> ExtractionQualityResult:
    """
    Validate technical quality, provenance preservation, and clinical safety.

    Never upgrades clinical_review_status, ingestion_allowed, or patient access.
    """
    cfg = config if config is not None else ExtractionConfig()
    failure_reasons: list[str] = []
    warnings: list[str] = list(document.extraction_warnings)

    # 1. Permission and safety gates
    perm_ok = (
        document.license_status in policy.allowed_license_statuses
        and permission.license_status in policy.allowed_license_statuses
        and permission.local_storage_permitted is True
        and permission.text_extraction_permitted is True
        and permission.candidate_review_processing_permitted is True
    )
    if not perm_ok:
        failure_reasons.append(
            "Document lacks verified local extraction and candidate-review permissions."
        )

    safety_ok = (
        document.clinical_review_status != "APPROVED"
        and document.ingestion_allowed is False
        and document.patient_facing_allowed is False
        and document.clinical_use_allowed is False
    )
    if not safety_ok:
        failure_reasons.append(
            "Safety violation: candidate extraction cannot set APPROVED, ingestion_allowed=True, "
            "patient_facing_allowed=True, or clinical_use_allowed=True."
        )

    # 2. Attribution and license restrictions preservation
    attribution_ok = True
    if permission.attribution_required:
        if not document.attribution_requirements or not document.attribution_requirements.strip():
            attribution_ok = False
            failure_reasons.append("Required attribution_requirements missing from extracted output.")
    restrictions_ok = True
    if permission.usage_restrictions:
        doc_res_set = set(document.usage_restrictions)
        if not set(permission.usage_restrictions).issubset(doc_res_set):
            restrictions_ok = False
            failure_reasons.append("License usage_restrictions were not preserved verbatim.")

    # 3. Format, language, MIME & SHA256 consistency
    format_ok = document.document_format in SUPPORTED_EXTRACTION_FORMATS
    if not format_ok:
        failure_reasons.append(f"Unsupported format: {document.document_format!r}")
    if content_type and document.document_format in ALLOWED_CONTENT_TYPES:
        base_mime = content_type.split(";", 1)[0].strip().lower()
        if base_mime not in ALLOWED_CONTENT_TYPES[document.document_format]:
            format_ok = False
            failure_reasons.append(
                f"Content type '{base_mime}' mismatches document_format '{document.document_format}'."
            )

    language_ok = document.language in SUPPORTED_EXTRACTION_LANGUAGES
    if not language_ok:
        failure_reasons.append(f"Unsupported language: {document.language!r}")

    sha_ok = True
    try:
        actual_sha = validate_sha256_format(document.raw_file_sha256)
        if expected_sha256 is not None:
            exp_norm = validate_sha256_format(expected_sha256)
            if not hmac.compare_digest(actual_sha, exp_norm):
                sha_ok = False
                failure_reasons.append("Extracted raw_file_sha256 does not match registry SHA256.")
    except SourceValidationError as error:
        sha_ok = False
        failure_reasons.append(str(error))

    # 4. Title & non-empty body content
    has_title_block = any(b.block_type == "title" for b in document.content_blocks)
    title_ok = bool(document.document_title.strip()) and (
        has_title_block or any(b.block_type == "heading" for b in document.content_blocks)
    )
    if not title_ok:
        failure_reasons.append("Document title block or heading is missing.")

    non_title_blocks = [b for b in document.content_blocks if b.block_type != "title"]
    body_chars = sum(len(b.original_text) for b in non_title_blocks)
    content_ok = len(non_title_blocks) > 0 and body_chars > 0
    if not content_ok:
        failure_reasons.append("Extracted body content is empty.")

    # 5. Unique block IDs, monotonic ordering, heading hierarchy & table checks
    ids_seen: set[str] = set()
    structure_ok = True
    complex_table = False
    for expected_idx, block in enumerate(document.content_blocks):
        if block.block_order != expected_idx or block.block_id in ids_seen:
            structure_ok = False
            failure_reasons.append("Invalid content block ordering or duplicate block_id.")
            break
        ids_seen.add(block.block_id)
        if not block.heading_hierarchy and block.block_type != "title":
            # Allowed only when a document has no title/headings above block, flag if missing entirely
            pass
        if isinstance(block, TableBlock):
            if not block.headers and not block.rows:
                structure_ok = False
                failure_reasons.append(f"Empty table block: {block.block_id}")
            if block.complex_structure_flag:
                complex_table = True

    # 6. Resource limit compliance (no silent truncation)
    stats = document.statistics
    limits_ok = (
        stats.raw_file_size_bytes <= cfg.max_input_file_bytes
        and stats.extracted_char_count <= cfg.max_extracted_chars
        and stats.content_block_count <= cfg.max_content_blocks
        and (stats.page_count is None or stats.page_count <= cfg.max_pdf_pages)
    )
    if not limits_ok:
        failure_reasons.append("Extracted artifact violates configured resource limits.")

    # 7. Boilerplate & abnormal duplication checks
    boilerplate_hits = 0
    long_texts: list[str] = []
    for blk in non_title_blocks:
        lowered = blk.original_text.lower()
        if any(phrase in lowered for phrase in _BOILERPLATE_PHRASES):
            boilerplate_hits += 1
        if len(blk.original_text) >= 60:
            long_texts.append(lowered)

    boilerplate_ok = True
    if non_title_blocks and (boilerplate_hits / len(non_title_blocks)) > 0.30:
        boilerplate_ok = False
        failure_reasons.append(
            f"Excessive website boilerplate detected ({boilerplate_hits}/{len(non_title_blocks)} blocks)."
        )
    elif boilerplate_hits > 0:
        warnings.append(
            f"Detected {boilerplate_hits} block(s) containing potential navigation/cookie boilerplate cues."
        )

    dup_counts = Counter(long_texts)
    repeated_long = [txt for txt, cnt in dup_counts.items() if cnt >= 3]
    if repeated_long:
        warnings.append(
            f"Detected {len(repeated_long)} long block text(s) repeated >= 3 times; verify for duplicate chrome."
        )

    # 8. Expected warning cues check
    warnings_preserved_ok = True
    if expected_warning_cues:
        full_lower = " ".join(b.original_text.lower() for b in document.content_blocks)
        missing_cues = [c for c in expected_warning_cues if c.lower() not in full_lower]
        if missing_cues:
            warnings_preserved_ok = False
            failure_reasons.append(
                "Expected source warning/contraindication text missing: " + ", ".join(missing_cues)
            )

    # 9. Review triggers (technically valid extraction needing human review attention)
    review_triggers: list[str] = []
    if document.publication_date is None or not document.document_version:
        review_triggers.append(
            "Missing exact publication_date and/or document_version in upstream source metadata."
        )
    if complex_table:
        review_triggers.append(
            "Document contains complex or irregular table structure requiring layout verification."
        )
    if content_ok and body_chars < min_prose_chars:
        review_triggers.append(
            f"Compact extracted body text ({body_chars} chars < {min_prose_chars}); verify article completeness."
        )
    if any(
        any(
            cue in w.lower()
            for cue in (
                "reading order",
                "image objects",
                "complex table",
                "hub/navigation-summary",
                "no extractable text",
            )
        )
        for w in warnings
    ):
        review_triggers.append(
            "Parser reported structural layout, multi-column, image-page, or hub-link warnings."
        )

    warnings.extend(review_triggers)

    checks = (
        ("extraction_permission_verified", perm_ok),
        ("clinical_safety_preserved", safety_ok),
        ("attribution_preserved", attribution_ok),
        ("usage_restrictions_preserved", restrictions_ok),
        ("format_and_mime_valid", format_ok),
        ("language_supported", language_ok),
        ("sha256_integrity_matches", sha_ok),
        ("title_present", title_ok),
        ("body_content_nonempty", content_ok),
        ("content_block_structure_valid", structure_ok),
        ("resource_limits_respected", limits_ok),
        ("no_excessive_boilerplate", boilerplate_ok),
        ("source_warnings_preserved", warnings_preserved_ok),
    )

    if not perm_ok:
        status: ExtractionQualityStatus = "BLOCKED"
        is_valid = False
        needs_review = True
    elif not all(flag for _, flag in checks):
        status = "FAILED"
        is_valid = False
        needs_review = True
    elif review_triggers:
        status = "REVIEW_REQUIRED"
        is_valid = True
        needs_review = True
    else:
        status = "PASS"
        is_valid = True
        needs_review = False

    dedup_warnings = tuple(dict.fromkeys(warnings))
    dedup_failures = tuple(dict.fromkeys(failure_reasons))

    return ExtractionQualityResult(
        source_id=document.source_id,
        quality_status=status,
        checks=checks,
        warnings=dedup_warnings,
        failure_reasons=dedup_failures,
        statistics=document.statistics,
        is_technically_valid=is_valid,
        requires_technical_review=needs_review,
        clinical_approval_granted=False,
        ingestion_allowed=False,
        patient_facing_allowed=False,
    )
