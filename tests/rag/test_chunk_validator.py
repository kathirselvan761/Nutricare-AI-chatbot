import hashlib
from datetime import date, datetime, timezone

from chatbot.rag.chunk_metadata import build_chunk_provenance_and_permissions
from chatbot.rag.chunk_validator import validate_document_chunks
from chatbot.rag.chunking_schemas import CleanedContentBlock, CleaningResult, TextPreservationResult
from chatbot.rag.extraction_schemas import (
    ExtractedDocument,
    ExtractionStatistics,
    HeadingBlock,
    ParagraphBlock,
    WarningBlock,
)
from chatbot.rag.medical_chunker import chunk_document_sections
from chatbot.rag.section_builder import build_medical_sections
from chatbot.rag.source_schemas import MedicalDocumentMetadata, MedicalSourceOrganization
from tests.rag.test_chunk_metadata import _policy


def _fixture_bundle():
    blocks = (
        HeadingBlock(
            block_id="who_val_blk_0000",
            block_type="title",
            block_order=0,
            heading_hierarchy=("WHO Diet",),
            source_location="h1",
            original_text="WHO Diet",
            heading_level=1,
        ),
        ParagraphBlock(
            block_id="who_val_blk_0001",
            block_order=1,
            heading_hierarchy=("WHO Diet",),
            source_location="p[1]",
            original_text="Limit salt < 5 g/day and do not add excess salt during cooking.",
        ),
        WarningBlock(
            block_id="who_val_blk_0002",
            block_order=2,
            heading_hierarchy=("WHO Diet",),
            source_location="div.warn[2]",
            original_text="Warning: Severe hypertension requires immediate clinician evaluation.",
            severity_hint="warning",
        ),
    )
    ext_doc = ExtractedDocument(
        schema_version="1.0.0",
        source_id="who_val_test",
        organization_id="who",
        document_title="WHO Diet",
        source_url="https://www.who.int/test",
        official_document_url="https://www.who.int/test",
        publication_date=date(2026, 1, 1),
        document_version="1.0",
        language="en",
        medical_domains=("general_nutrition",),
        target_audience="general_public",
        geographic_scope="Global",
        license_status="CREATIVE_COMMONS_VERIFIED",
        license_reference="CC BY-NC-SA 3.0 IGO",
        attribution_requirements="WHO 2026",
        usage_restrictions=("Non-commercial only.",),
        raw_file_path="raw/who_val_test.html",
        raw_file_sha256="a" * 64,
        extraction_timestamp="2026-12-17T00:00:00+00:00",
        extraction_method="html_beautifulsoup",
        parser_version="1.0",
        document_format="html",
        content_blocks=blocks,
        statistics=ExtractionStatistics(
            raw_file_size_bytes=500,
            extracted_char_count=150,
            extracted_word_count=25,
            heading_count=1,
            paragraph_count=1,
            list_count=0,
            table_count=0,
            warning_count=1,
            reference_count=0,
            footnote_count=0,
            content_block_count=3,
            extraction_duration_seconds=0.01,
            extraction_warning_count=0,
        ),
        extraction_quality_status="PASS",
    )
    cblocks = tuple(
        CleanedContentBlock(
            block_id=b.block_id,
            block_type=b.block_type,
            block_order=b.block_order,
            heading_hierarchy=b.heading_hierarchy,
            source_location=b.source_location,
            original_text=b.original_text,
            cleaned_text=b.original_text,
            heading_level=getattr(b, "heading_level", None),
        )
        for b in blocks
    )
    cres = CleaningResult(
        source_id="who_val_test",
        organization_id="who",
        document_title="WHO Diet",
        raw_file_sha256="a" * 64,
        extracted_document_sha256="b" * 64,
        cleaning_version="1.0",
        cleaned_timestamp="2026-12-17T00:00:00+00:00",
        cleaned_blocks=cblocks,
        preservation_result=TextPreservationResult(source_id="who_val_test", passed=True),
    )
    reg_doc = MedicalDocumentMetadata(
        source_id="who_val_test",
        organization_id="who",
        document_title="WHO Diet",
        document_type="html",
        source_url="https://www.who.int/test",
        official_document_url="https://www.who.int/test",
        publication_date=date(2026, 1, 1),
        document_version="1.0",
        language="en",
        medical_domains=("general_nutrition",),
        target_audience="general_public",
        geographic_scope="Global",
        local_file_path="raw/who_val_test.html",
        file_sha256="a" * 64,
        license_status="CREATIVE_COMMONS_VERIFIED",
        license_reference="CC BY-NC-SA 3.0 IGO",
        usage_permission_verified=True,
        source_authenticity_verified=True,
    )
    org = MedicalSourceOrganization(
        organization_id="who",
        organization_name="WHO",
        official_website="https://www.who.int/",
        allowed_domains=["www.who.int"],
        country_or_region="Global",
        organization_type="international_health_agency",
        supported_medical_domains=["general_nutrition"],
        organization_status="ACTIVE",
        verification_status="VERIFIED",
        verification_date=date(2026, 12, 17),
    )
    prov, perm, _ = build_chunk_provenance_and_permissions(
        registry_doc=reg_doc,
        organization=org,
        policy=_policy(),
        extracted_doc=ext_doc,
        extracted_document_sha256="b" * 64,
        candidate_meta=None,
        downloaded_at_utc="2026-12-17T00:00:00+00:00",
        reference_utc=datetime(2026, 12, 17, 1, 0, tzinfo=timezone.utc),
    )
    sections = build_medical_sections(cres)
    chunks = chunk_document_sections(
        cleaning_result=cres,
        sections=sections,
        registry_doc=reg_doc,
        license_reference=perm.license_reference,
        attribution_requirements=perm.attribution_requirements,
        usage_restrictions=perm.usage_restrictions,
        refresh_requirements=perm.refresh_requirements,
    )
    return ext_doc, cres, prov, perm, chunks


def test_chunk_validator_passes_clean_bundle_and_catches_tampering() -> None:
    ext_doc, cres, prov, perm, chunks = _fixture_bundle()
    ok_res = validate_document_chunks(
        extracted_doc=ext_doc,
        cleaning_result=cres,
        chunks=chunks,
        provenance=prov,
        permissions=perm,
    )
    assert ok_res.quality_status == "PASS"
    assert ok_res.source_coverage_ratio == 1.0
    assert ok_res.excluded_block_ids == ()
    assert ok_res.clinical_approval_granted is False
    assert ok_res.ingestion_allowed is False

    # Bad SHA / altered number fails closed
    bad_text = "[WHO Diet]\nLimit salt and add excess salt during cooking."
    tampered_chunk = chunks[0].model_copy(
        update={
            "chunk_text": bad_text,
            "chunk_sha256": hashlib.sha256(bad_text.encode("utf-8")).hexdigest(),
        }
    )
    fail_res = validate_document_chunks(
        extracted_doc=ext_doc,
        cleaning_result=cres,
        chunks=(tampered_chunk,),
        provenance=prov,
        permissions=perm,
    )
    assert fail_res.quality_status == "FAILED"
    assert any("numerical" in r.lower() or "negation" in r.lower() for r in fail_res.failure_reasons)

    # Stale permission triggers BLOCKED
    stale_perm = perm.model_copy(update={"freshness_status": "STALE", "chunking_permitted": False})
    blk_res = validate_document_chunks(
        extracted_doc=ext_doc,
        cleaning_result=cres,
        chunks=chunks,
        provenance=prov,
        permissions=stale_perm,
    )
    assert blk_res.quality_status == "BLOCKED"


def test_chunk_validator_allows_numbers_and_negations_in_headings() -> None:
    ext_doc, cres, prov, perm, _ = _fixture_bundle()
    h2_blk = HeadingBlock(
        block_id="who_val_blk_0003",
        block_type="heading",
        block_order=3,
        heading_hierarchy=("WHO Diet", "Type 2 Diabetes With No Added Sugar"),
        source_location="h2[3]",
        original_text="Type 2 Diabetes With No Added Sugar",
        heading_level=2,
    )
    p2_blk = ParagraphBlock(
        block_id="who_val_blk_0004",
        block_order=4,
        heading_hierarchy=("WHO Diet", "Type 2 Diabetes With No Added Sugar"),
        source_location="p[4]",
        original_text="Choose whole grains daily.",
    )
    ext2 = ext_doc.model_copy(
        update={
            "content_blocks": (*ext_doc.content_blocks, h2_blk, p2_blk),
            "statistics": ext_doc.statistics.model_copy(update={"content_block_count": 5}),
        }
    )
    c2_h = CleanedContentBlock(
        block_id=h2_blk.block_id,
        block_type="heading",
        block_order=3,
        heading_hierarchy=h2_blk.heading_hierarchy,
        source_location=h2_blk.source_location,
        original_text=h2_blk.original_text,
        cleaned_text=h2_blk.original_text,
        heading_level=2,
    )
    c2_p = CleanedContentBlock(
        block_id=p2_blk.block_id,
        block_type="paragraph",
        block_order=4,
        heading_hierarchy=p2_blk.heading_hierarchy,
        source_location=p2_blk.source_location,
        original_text=p2_blk.original_text,
        cleaned_text=p2_blk.original_text,
    )
    cres2 = cres.model_copy(update={"cleaned_blocks": (*cres.cleaned_blocks, c2_h, c2_p)})
    reg_doc = MedicalDocumentMetadata(
        source_id="who_val_test",
        organization_id="who",
        document_title="WHO Diet",
        document_type="html",
        source_url="https://www.who.int/test",
        official_document_url="https://www.who.int/test",
        publication_date=date(2026, 1, 1),
        document_version="1.0",
        language="en",
        medical_domains=("general_nutrition",),
        target_audience="general_public",
        geographic_scope="Global",
        local_file_path="raw/who_val_test.html",
        file_sha256="a" * 64,
        license_status="CREATIVE_COMMONS_VERIFIED",
        license_reference="CC BY-NC-SA 3.0 IGO",
        usage_permission_verified=True,
        source_authenticity_verified=True,
    )
    sections2 = build_medical_sections(cres2)
    chunks2 = chunk_document_sections(
        cleaning_result=cres2,
        sections=sections2,
        registry_doc=reg_doc,
        license_reference=perm.license_reference,
        attribution_requirements=perm.attribution_requirements,
        usage_restrictions=perm.usage_restrictions,
        refresh_requirements=perm.refresh_requirements,
    )
    res = validate_document_chunks(
        extracted_doc=ext2,
        cleaning_result=cres2,
        chunks=chunks2,
        provenance=prov,
        permissions=perm,
    )
    assert res.quality_status == "PASS"
    assert res.source_coverage_ratio == 1.0
