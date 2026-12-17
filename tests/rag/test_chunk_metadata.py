from datetime import date, datetime, timedelta, timezone
import json

from chatbot.rag.chunk_metadata import (
    assess_source_freshness,
    build_chunk_provenance_and_permissions,
)
from chatbot.rag.extraction_schemas import ExtractedDocument, ExtractionStatistics, HeadingBlock, ParagraphBlock
from chatbot.rag.source_config import MEDICAL_SOURCE_POLICY_PATH
from chatbot.rag.source_schemas import (
    MedicalDocumentMetadata,
    MedicalSourceOrganization,
    MedicalSourcePolicy,
)


def _policy() -> MedicalSourcePolicy:
    return MedicalSourcePolicy(**json.loads(MEDICAL_SOURCE_POLICY_PATH.read_text(encoding="utf-8")))


def _nhs_org() -> MedicalSourceOrganization:
    return MedicalSourceOrganization(
        organization_id="nhs",
        organization_name="National Health Service",
        official_website="https://www.nhs.uk/",
        allowed_domains=["www.nhs.uk", "nhs.uk"],
        country_or_region="United Kingdom",
        organization_type="public_health_portal",
        supported_medical_domains=["general_nutrition"],
        organization_status="ACTIVE",
        verification_status="VERIFIED",
        verification_date=date(2026, 12, 17),
    )


def test_nhs_7_day_freshness_enforcement_offline() -> None:
    dl_time = "2026-12-10T00:00:00+00:00"
    req = "NHS OGL v3.0 requires attribution with copy date (2026-12-10) or 7-day refresh."

    fresh_status, fresh_reason = assess_source_freshness(
        refresh_requirements=req,
        downloaded_at_utc=dl_time,
        reference_utc=datetime(2026, 12, 15, 0, 0, tzinfo=timezone.utc),
    )
    assert fresh_status == "FRESH"
    assert fresh_reason is None

    stale_status, stale_reason = assess_source_freshness(
        refresh_requirements=req,
        downloaded_at_utc=dl_time,
        reference_utc=datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc),
    )
    assert stale_status == "STALE"
    assert stale_reason is not None and "7-day" in stale_reason


def test_chunk_metadata_inherits_provenance_and_blocks_stale_doc() -> None:
    blocks = (
        HeadingBlock(
            block_id="nhs_diet_blk_0000",
            block_type="title",
            block_order=0,
            heading_hierarchy=("Balanced Diet",),
            source_location="h1",
            original_text="Balanced Diet",
            heading_level=1,
        ),
        ParagraphBlock(
            block_id="nhs_diet_blk_0001",
            block_order=1,
            heading_hierarchy=("Balanced Diet",),
            source_location="p[1]",
            original_text="Eat at least 5 portions of fruit and vegetables daily.",
        ),
    )
    ext_doc = ExtractedDocument(
        schema_version="1.0.0",
        source_id="nhs_balanced_diet",
        organization_id="nhs",
        document_title="Balanced Diet",
        source_url="https://www.nhs.uk/live-well/eat-well/",
        official_document_url="https://www.nhs.uk/live-well/eat-well/",
        publication_date=date(2022, 2, 23),
        document_version="1.0",
        language="en",
        medical_domains=("general_nutrition",),
        target_audience="general_public",
        geographic_scope="United Kingdom",
        license_status="OPEN_ACCESS_VERIFIED",
        license_reference="OGL v3.0",
        attribution_requirements="NHS Website 2026-12-10",
        usage_restrictions=("7-day refresh required.",),
        refresh_requirements="NHS OGL v3.0 requires attribution with copy date or 7-day refresh.",
        raw_file_path="raw/nhs_balanced_diet.html",
        raw_file_sha256="a" * 64,
        extraction_timestamp="2026-12-10T01:00:00+00:00",
        extraction_method="html_beautifulsoup",
        parser_version="1.0",
        document_format="html",
        content_blocks=blocks,
        statistics=ExtractionStatistics(
            raw_file_size_bytes=500,
            extracted_char_count=70,
            extracted_word_count=12,
            heading_count=1,
            paragraph_count=1,
            list_count=0,
            table_count=0,
            warning_count=0,
            reference_count=0,
            footnote_count=0,
            content_block_count=2,
            extraction_duration_seconds=0.01,
            extraction_warning_count=0,
        ),
        extraction_quality_status="PASS",
    )
    reg_doc = MedicalDocumentMetadata(
        source_id="nhs_balanced_diet",
        organization_id="nhs",
        document_title="Balanced Diet",
        document_type="html",
        source_url="https://www.nhs.uk/live-well/eat-well/",
        official_document_url="https://www.nhs.uk/live-well/eat-well/",
        publication_date=date(2022, 2, 23),
        document_version="1.0",
        language="en",
        medical_domains=("general_nutrition",),
        target_audience="general_public",
        geographic_scope="United Kingdom",
        local_file_path="raw/nhs_balanced_diet.html",
        file_sha256="a" * 64,
        license_status="OPEN_ACCESS_VERIFIED",
        license_reference="OGL v3.0",
        usage_permission_verified=True,
        source_authenticity_verified=True,
    )

    prov, perm, reasons = build_chunk_provenance_and_permissions(
        registry_doc=reg_doc,
        organization=_nhs_org(),
        policy=_policy(),
        extracted_doc=ext_doc,
        extracted_document_sha256="b" * 64,
        candidate_meta=None,
        downloaded_at_utc="2026-12-01T00:00:00+00:00",
        reference_utc=datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc),
    )
    assert prov.raw_file_sha256 == "a" * 64
    assert prov.extracted_document_sha256 == "b" * 64
    assert perm.freshness_status == "STALE"
    assert perm.chunking_permitted is False
    assert perm.ingestion_allowed is False
    assert any("refresh" in r.lower() for r in reasons)
