from datetime import date
import json
from pathlib import Path

from chatbot.rag.extraction_schemas import (
    DocumentPermissionMetadata,
    ExtractedDocument,
    ExtractionStatistics,
    HeadingBlock,
    ParagraphBlock,
    TableBlock,
    WarningBlock,
)
from chatbot.rag.extraction_validator import validate_extracted_document
from chatbot.rag.source_config import MEDICAL_SOURCE_POLICY_PATH
from chatbot.rag.source_schemas import MedicalSourcePolicy


def _load_policy() -> MedicalSourcePolicy:
    return MedicalSourcePolicy(**json.loads(MEDICAL_SOURCE_POLICY_PATH.read_text(encoding="utf-8")))


def _make_permission(**overrides) -> DocumentPermissionMetadata:
    base = {
        "license_status": "PUBLIC_DOMAIN_VERIFIED",
        "license_reference": "Public Domain",
        "attribution_required": True,
        "attribution_text": "Source: Official Agency.",
        "usage_restrictions": ("Attribution required",),
        "local_download_permitted": True,
        "local_storage_permitted": True,
        "text_extraction_permitted": True,
        "candidate_review_processing_permitted": True,
        "rag_processing_permitted": True,
    }
    base.update(overrides)
    return DocumentPermissionMetadata(**base)


def _make_doc(
    *,
    blocks=None,
    pub_date: date | None = date(2026, 1, 1),
    doc_ver: str | None = "1.0",
    sha: str = "a" * 64,
    attribution: str | None = "Source: Official Agency.",
    restrictions: tuple[str, ...] = ("Attribution required",),
    warnings: tuple[str, ...] = (),
) -> ExtractedDocument:
    if blocks is None:
        blocks = (
            HeadingBlock(
                block_id="cdc_test_blk_0000",
                block_type="title",
                block_order=0,
                heading_hierarchy=("Hypertension Guidance",),
                source_location="html:h1",
                original_text="Hypertension Guidance",
                heading_level=1,
            ),
            ParagraphBlock(
                block_id="cdc_test_blk_0001",
                block_order=1,
                heading_hierarchy=("Hypertension Guidance",),
                source_location="html:p[1]",
                original_text=(
                    "Normal blood pressure is less than 120/80 mm Hg. Do not discontinue prescribed "
                    "antihypertensive medications abruptly. Reduce dietary sodium intake below 2,300 mg "
                    "daily and maintain regular physical activity at least 150 minutes every week across "
                    "a balanced healthy lifestyle plan."
                ),
            ),
            WarningBlock(
                block_id="cdc_test_blk_0002",
                block_order=2,
                heading_hierarchy=("Hypertension Guidance",),
                source_location="html:div.warning[2]",
                original_text="Warning: Seek emergency care for chest pain or BP >= 180/120 mm Hg.",
                severity_hint="warning",
            ),
        )
    text_total = sum(len(b.original_text) for b in blocks)
    words_total = sum(len(b.original_text.split()) for b in blocks)
    stats = ExtractionStatistics(
        raw_file_size_bytes=4096,
        extracted_char_count=text_total,
        extracted_word_count=words_total,
        heading_count=sum(1 for b in blocks if b.block_type in ("title", "heading")),
        paragraph_count=sum(1 for b in blocks if b.block_type == "paragraph"),
        list_count=0,
        table_count=sum(1 for b in blocks if b.block_type == "table"),
        warning_count=sum(1 for b in blocks if b.block_type in ("warning", "note")),
        reference_count=0,
        footnote_count=0,
        content_block_count=len(blocks),
        page_count=None,
        extraction_duration_seconds=0.01,
        extraction_warning_count=len(warnings),
    )
    return ExtractedDocument(
        source_id="cdc_test_htn",
        organization_id="cdc",
        document_title="Hypertension Guidance",
        source_url="https://www.cdc.gov/high-blood-pressure/about/index.html",
        official_document_url="https://www.cdc.gov/high-blood-pressure/about/index.html",
        publication_date=pub_date,
        document_version=doc_ver,
        language="en",
        medical_domains=("hypertension",),
        target_audience="general_public",
        geographic_scope="United States",
        license_status="PUBLIC_DOMAIN_VERIFIED",
        license_reference="Public Domain",
        attribution_requirements=attribution,
        usage_restrictions=restrictions,
        raw_file_path="raw/cdc_test_htn.html",
        raw_file_sha256=sha,
        extraction_timestamp="2026-12-17T00:00:00+00:00",
        extraction_method="html_beautifulsoup",
        parser_version="nutricare-extractor/1.0.0",
        document_format="html",
        content_blocks=blocks,
        statistics=stats,
        extraction_quality_status="PASS",
        extraction_warnings=warnings,
    )


def test_validator_pass_and_review_required_conditions() -> None:
    policy = _load_policy()
    perm = _make_permission()

    clean_res = validate_extracted_document(_make_doc(), perm, policy, expected_sha256="a" * 64)
    assert clean_res.quality_status == "PASS"
    assert clean_res.is_technically_valid is True
    assert clean_res.clinical_approval_granted is False
    assert clean_res.ingestion_allowed is False

    # Missing publication date or complex table triggers REVIEW_REQUIRED
    no_pub = validate_extracted_document(_make_doc(pub_date=None), perm, policy)
    assert no_pub.quality_status == "REVIEW_REQUIRED"
    assert no_pub.requires_technical_review is True

    complex_tbl_blocks = (
        HeadingBlock(
            block_id="cdc_test_blk_0000",
            block_type="title",
            block_order=0,
            heading_hierarchy=("Guide",),
            source_location="h1",
            original_text="Guide",
            heading_level=1,
        ),
        TableBlock(
            block_id="cdc_test_blk_0001",
            block_order=1,
            heading_hierarchy=("Guide",),
            source_location="table[1]",
            original_text="ColA | ColB\n1 | 2 " + ("medical details " * 25),
            headers=("ColA", "ColB"),
            rows=(("1", "2"),),
            complex_structure_flag=True,
        ),
    )
    tbl_res = validate_extracted_document(_make_doc(blocks=complex_tbl_blocks), perm, policy)
    assert tbl_res.quality_status == "REVIEW_REQUIRED"


def test_validator_failures_and_blocked_conditions() -> None:
    policy = _load_policy()
    perm = _make_permission()

    # SHA256 mismatch
    sha_fail = validate_extracted_document(_make_doc(sha="a" * 64), perm, policy, expected_sha256="b" * 64)
    assert sha_fail.quality_status == "FAILED"
    assert sha_fail.is_technically_valid is False

    # Missing attribution
    attr_fail = validate_extracted_document(_make_doc(attribution=None), perm, policy)
    assert attr_fail.quality_status == "FAILED"

    # Missing restriction preservation
    res_fail = validate_extracted_document(_make_doc(restrictions=()), perm, policy)
    assert res_fail.quality_status == "FAILED"

    # Missing expected source warnings
    warn_fail = validate_extracted_document(
        _make_doc(),
        perm,
        policy,
        expected_warning_cues=("anaphylaxis contraindication",),
    )
    assert warn_fail.quality_status == "FAILED"

    # Excessive boilerplate
    boilerplate_blocks = (
        HeadingBlock(
            block_id="cdc_test_blk_0000",
            block_type="title",
            block_order=0,
            heading_hierarchy=("Guide",),
            source_location="h1",
            original_text="Guide",
            heading_level=1,
        ),
        ParagraphBlock(
            block_id="cdc_test_blk_0001",
            block_order=1,
            heading_hierarchy=("Guide",),
            source_location="p[1]",
            original_text="Skip to main content and accept all cookies on this site.",
        ),
        ParagraphBlock(
            block_id="cdc_test_blk_0002",
            block_order=2,
            heading_hierarchy=("Guide",),
            source_location="p[2]",
            original_text="Subscribe to our newsletter and share this page on social.",
        ),
    )
    bp_fail = validate_extracted_document(_make_doc(blocks=boilerplate_blocks), perm, policy)
    assert bp_fail.quality_status == "FAILED"

    # Blocked when extraction permission missing
    blocked_perm = _make_permission(
        text_extraction_permitted=False,
        candidate_review_processing_permitted=False,
    )
    blk_res = validate_extracted_document(_make_doc(), blocked_perm, policy)
    assert blk_res.quality_status == "BLOCKED"
    assert blk_res.is_technically_valid is False
