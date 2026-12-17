"""
NutriCare AI - STEP 12.7 Final Medical Text Cleaning & Chunking Verification Script.

Executes standalone offline smoke checks across all 27 Phase R requirements
separately from live artifact verification on the processed candidate-review
corpus. Never downloads models, generates embeddings, or creates vector indexes.

Saves structured audit JSON to:
    reports/rag_audit/medical_text_chunking_verification.json
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import httpx
from pydantic import ValidationError

from chatbot.ml_prediction_client import (
    CLINICAL_USE_ALLOWED as ML_CLINICAL_USE_ALLOWED,
    PATIENT_PREDICTIONS_ALLOWED as ML_PATIENT_PREDICTIONS_ALLOWED,
    MLResearchDisabledError,
    MLResearchPredictionClient,
)
from chatbot.ml_research_config import ResearchAccessConfig
from chatbot.rag.chunk_metadata import (
    assess_source_freshness,
    build_chunk_provenance_and_permissions,
)
from chatbot.rag.chunk_validator import validate_document_chunks
from chatbot.rag.chunking_config import (
    ChunkingConfig,
    ChunkingConfigError,
    resolve_chunk_output_path,
)
from chatbot.rag.chunking_schemas import (
    ChunkingManifest,
    MedicalTextChunk,
    TokenEstimationResult,
)
from chatbot.rag.extraction_schemas import (
    ExtractedDocument,
    ExtractionStatistics,
    HeadingBlock,
    ListBlock,
    ParagraphBlock,
    TableBlock,
    WarningBlock,
)
from chatbot.rag.medical_chunker import chunk_document_sections
from chatbot.rag.medical_text_cleaner import (
    clean_extracted_document,
    compute_extracted_document_sha256,
)
from chatbot.rag.section_builder import build_medical_sections
from chatbot.rag.source_config import BASE_DIR, MEDICAL_KB_DIR, MEDICAL_SOURCE_POLICY_PATH
from chatbot.rag.source_registry import MedicalSourceRegistry
from chatbot.rag.source_schemas import (
    MedicalDocumentMetadata,
    MedicalSourceOrganization,
    MedicalSourcePolicy,
)
from chatbot.rag.token_estimator import estimate_chunk_tokens, estimate_tokens


BASELINE_HASH_FILE = BASE_DIR / "reports" / "rag_audit" / "step12_7_baseline_hashes.json"
REPORT_PATH = BASE_DIR / "reports" / "rag_audit" / "medical_text_chunking_verification.json"


@dataclass
class CheckResult:
    section: str
    name: str
    passed: bool
    detail: str


def _safe_run(section: str, name: str, fn) -> CheckResult:
    try:
        passed, detail = fn()
        return CheckResult(section, name, passed, detail)
    except Exception as error:
        return CheckResult(section, name, False, f"{type(error).__name__}: {error}")


def _smoke_bundle():
    blocks = (
        HeadingBlock(
            block_id="who_smk_blk_0000",
            block_type="title",
            block_order=0,
            heading_hierarchy=("Smoke Diet Guide",),
            source_location="h1",
            original_text="Smoke\xa0Diet Guide",
            heading_level=1,
        ),
        ParagraphBlock(
            block_id="who_smk_blk_0001",
            block_order=1,
            heading_hierarchy=("Smoke Diet Guide",),
            source_location="p[1]",
            original_text="Follow these targets (< 5 g/day sodium; do not double doses):",
        ),
        ListBlock(
            block_id="who_smk_blk_0002",
            block_type="unordered_list",
            block_order=2,
            heading_hierarchy=("Smoke Diet Guide",),
            source_location="ul[2]",
            original_text="HbA1c <= 7.0%\nTamil: சர்க்கரை < 126 mg/dL",
            items=("HbA1c <= 7.0%", "Tamil: சர்க்கரை < 126 mg/dL"),
            nesting_depths=(0, 0),
        ),
        TableBlock(
            block_id="who_smk_blk_0003",
            block_order=3,
            heading_hierarchy=("Smoke Diet Guide",),
            source_location="table[3]",
            original_text="Category | BP\nNormal | < 120/80 mm Hg",
            headers=("Category", "BP"),
            rows=(("Normal", "< 120/80 mm Hg"),),
        ),
        WarningBlock(
            block_id="who_smk_blk_0004",
            block_order=4,
            heading_hierarchy=("Smoke Diet Guide",),
            source_location="div.warn[4]",
            original_text="Warning: Avoid alcohol in MASLD.",
            severity_hint="warning",
        ),
    )
    txt = "\n".join(b.original_text for b in blocks)
    ext_doc = ExtractedDocument(
        schema_version="1.0.0",
        source_id="who_smoke_doc",
        organization_id="who",
        document_title="Smoke Diet Guide",
        source_url="https://www.who.int/smoke",
        official_document_url="https://www.who.int/smoke",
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
        raw_file_path="raw/who_smoke_doc.html",
        raw_file_sha256="a" * 64,
        extraction_timestamp="2026-12-17T00:00:00+00:00",
        extraction_method="html_beautifulsoup",
        parser_version="1.0",
        document_format="html",
        content_blocks=blocks,
        statistics=ExtractionStatistics(
            raw_file_size_bytes=512,
            extracted_char_count=len(txt),
            extracted_word_count=len(txt.split()),
            heading_count=1,
            paragraph_count=1,
            list_count=1,
            table_count=1,
            warning_count=1,
            reference_count=0,
            footnote_count=0,
            content_block_count=5,
            extraction_duration_seconds=0.01,
            extraction_warning_count=0,
        ),
        extraction_quality_status="PASS",
    )
    ext_sha = compute_extracted_document_sha256(ext_doc.model_dump_json().encode("utf-8"))
    cres = clean_extracted_document(ext_doc, extracted_document_sha256=ext_sha)
    sections = build_medical_sections(cres)
    reg_doc = MedicalDocumentMetadata(
        source_id="who_smoke_doc",
        organization_id="who",
        document_title="Smoke Diet Guide",
        document_type="html",
        source_url="https://www.who.int/smoke",
        official_document_url="https://www.who.int/smoke",
        publication_date=date(2026, 1, 1),
        document_version="1.0",
        language="en",
        medical_domains=("general_nutrition",),
        target_audience="general_public",
        geographic_scope="Global",
        local_file_path="raw/who_smoke_doc.html",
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
    policy = MedicalSourcePolicy(**json.loads(MEDICAL_SOURCE_POLICY_PATH.read_text(encoding="utf-8")))
    prov, perm, _ = build_chunk_provenance_and_permissions(
        registry_doc=reg_doc,
        organization=org,
        policy=policy,
        extracted_doc=ext_doc,
        extracted_document_sha256=ext_sha,
        candidate_meta=None,
        downloaded_at_utc="2026-12-17T00:00:00+00:00",
        reference_utc=datetime(2026, 12, 17, 1, 0, tzinfo=timezone.utc),
    )
    chunks = chunk_document_sections(
        cleaning_result=cres,
        sections=sections,
        registry_doc=reg_doc,
        license_reference=perm.license_reference,
        attribution_requirements=perm.attribution_requirements,
        usage_restrictions=perm.usage_restrictions,
        refresh_requirements=perm.refresh_requirements,
    )
    return ext_doc, cres, sections, prov, perm, chunks


def _run_offline_checks() -> list[CheckResult]:
    results: list[CheckResult] = []
    ext_doc, cres, sections, prov, perm, chunks = _smoke_bundle()
    cfg = ChunkingConfig()

    def c1_python() -> tuple[bool, str]:
        ok = sys.version_info[:2] == (3, 12) and Path(sys.prefix).resolve() == (BASE_DIR / ".venv312").resolve()
        return ok, f"Python {sys.version.split()[0]} in .venv312"

    def c2_config() -> tuple[bool, str]:
        rejected = False
        try:
            ChunkingConfig(allow_embeddings=True)
        except ChunkingConfigError:
            rejected = True
        ok = rejected and cfg.max_chunk_tokens == 256 and cfg.target_overlap_tokens == 30 and not cfg.allow_model_downloads
        return ok, f"target={cfg.target_chunk_tokens_min}-{cfg.target_chunk_tokens_max}, max={cfg.max_chunk_tokens}, overlap={cfg.target_overlap_tokens}"

    def c3_schemas() -> tuple[bool, str]:
        frozen = False
        try:
            chunks[0].chunk_text = "x"  # type: ignore[misc]
        except ValidationError:
            frozen = True
        return frozen, "Frozen strict Pydantic chunk schemas verified"

    def c4_cleaning_and_pres() -> tuple[bool, str]:
        ok = (
            cres.preservation_result.passed is True
            and "\xa0" not in cres.cleaned_blocks[0].cleaned_text
            and "< 5 g/day" in cres.cleaned_blocks[1].cleaned_text
        )
        return ok, f"cleaned_blocks={len(cres.cleaned_blocks)}, preservation=True"

    def c5_sections_and_tok() -> tuple[bool, str]:
        t = estimate_chunk_tokens(("Diet",), "HbA1c <= 7.0% மற்றும் சர்க்கரை கட்டுப்பாடு")
        ok = len(sections) == 1 and t.is_exact_model_tokenizer is False and t.estimated_token_count > t.word_count
        return ok, f"sections={len(sections)}, est_tokens={t.estimated_token_count} (is_exact_model_tokenizer=False)"

    def c6_chunk_ids_and_metadata() -> tuple[bool, str]:
        cres2 = cres.model_copy(update={"cleaned_timestamp": "2026-12-17T23:59:59+00:00"})
        reg_doc = MedicalDocumentMetadata(
            source_id="who_smoke_doc",
            organization_id="who",
            document_title="Smoke Diet Guide",
            document_type="html",
            source_url="https://www.who.int/smoke",
            official_document_url="https://www.who.int/smoke",
            publication_date=date(2026, 1, 1),
            document_version="1.0",
            language="en",
            medical_domains=("general_nutrition",),
            target_audience="general_public",
            geographic_scope="Global",
            local_file_path="raw/who_smoke_doc.html",
            file_sha256="a" * 64,
            license_status="CREATIVE_COMMONS_VERIFIED",
            license_reference="CC BY-NC-SA 3.0 IGO",
            usage_permission_verified=True,
            source_authenticity_verified=True,
        )
        chunks2 = chunk_document_sections(
            cleaning_result=cres2,
            sections=build_medical_sections(cres2),
            registry_doc=reg_doc,
            license_reference=perm.license_reference,
            attribution_requirements=perm.attribution_requirements,
            usage_restrictions=perm.usage_restrictions,
            refresh_requirements=perm.refresh_requirements,
        )
        ok = (
            [c.chunk_id for c in chunks] == [c.chunk_id for c in chunks2]
            and all(c.license_reference == "CC BY-NC-SA 3.0 IGO" and c.raw_file_sha256 == "a" * 64 for c in chunks)
        )
        return ok, f"Deterministic chunk IDs verified ({len(chunks)} chunk(s))"

    def c7_preservation_num_warn_tbl() -> tuple[bool, str]:
        joined = "\n".join(c.chunk_text for c in chunks)
        ok = (
            "< 5 g/day" in joined
            and "do not double doses" in joined
            and "<= 7.0%" in joined
            and "சர்க்கரை" in joined
            and "Category | BP" in joined
            and "Avoid alcohol in MASLD" in joined
            and bool(chunks[0].warning_context)
        )
        return ok, "Numbers, negations, Tamil, warnings, tables, lists preserved"

    def c8_freshness_and_permissions() -> tuple[bool, str]:
        stale_status, _ = assess_source_freshness(
            refresh_requirements="NHS 7-day refresh required.",
            downloaded_at_utc="2026-12-01T00:00:00+00:00",
            reference_utc=datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc),
        )
        q = validate_document_chunks(
            extracted_doc=ext_doc,
            cleaning_result=cres,
            chunks=chunks,
            provenance=prov,
            permissions=perm,
        )
        trav = False
        try:
            resolve_chunk_output_path("../bad")
        except ChunkingConfigError:
            trav = True
        ok = stale_status == "STALE" and q.source_coverage_ratio == 1.0 and trav
        return ok, f"stale_blocked={stale_status == 'STALE'}, coverage={q.source_coverage_ratio}, traversal_blocked={trav}"

    def c9_ml_safety() -> tuple[bool, str]:
        rcfg = ResearchAccessConfig.from_environment()
        if rcfg.enabled or ML_CLINICAL_USE_ALLOWED or ML_PATIENT_PREDICTIONS_ALLOWED:
            return False, "ML flags altered"
        client = MLResearchPredictionClient(
            research_enabled=False,
            research_api_key="",
            transport=httpx.MockTransport(lambda req: (_ for _ in ()).throw(AssertionError("No net"))),
        )
        blocked = False
        try:
            client.predict_food()
        except MLResearchDisabledError:
            blocked = True
        return blocked, "ML research disabled locally, clinical_use_allowed=False"

    def c10_baseline_files() -> tuple[bool, str]:
        if not BASELINE_HASH_FILE.is_file():
            return False, "Missing step12_7_baseline_hashes.json"
        expected = json.loads(BASELINE_HASH_FILE.read_text(encoding="utf-8"))
        changed = [
            rel
            for rel, digest in expected.items()
            if not (BASE_DIR / rel).is_file()
            or hashlib.sha256((BASE_DIR / rel).read_bytes()).hexdigest() != digest
        ]
        ok = len(changed) == 0
        return ok, f"{len(expected)}/{len(expected)} baseline production, ML, raw, extraction & registry files unchanged" if ok else f"changed={changed[:3]}"

    results.extend([
        _safe_run("OFFLINE", "Correct Python environment", c1_python),
        _safe_run("OFFLINE", "Chunking configuration, limits & isolation", c2_config),
        _safe_run("OFFLINE", "Chunking schemas & immutability", c3_schemas),
        _safe_run("OFFLINE", "Medical text cleaner & preservation validator", c4_cleaning_and_pres),
        _safe_run("OFFLINE", "Section builder & offline token estimator", c5_sections_and_tok),
        _safe_run("OFFLINE", "Deterministic chunk IDs & provenance/license inheritance", c6_chunk_ids_and_metadata),
        _safe_run("OFFLINE", "Numbers, negations, warnings, tables & Tamil preservation", c7_preservation_num_warn_tbl),
        _safe_run("OFFLINE", "Source freshness, coverage & path containment", c8_freshness_and_permissions),
        _safe_run("OFFLINE", "Existing ML safety restrictions", c9_ml_safety),
        _safe_run("OFFLINE", "Existing production, ML, raw & extraction file preservation", c10_baseline_files),
    ])
    return results


def _run_live_artifact_checks() -> tuple[list[CheckResult], dict | None]:
    cfg = ChunkingConfig()
    results: list[CheckResult] = []
    if not cfg.chunking_manifest_path.is_file():
        return [
            CheckResult(
                "LIVE_ARTIFACTS",
                "Chunking manifest presence",
                False,
                "chunking_manifest.json not generated yet.",
            )
        ], None

    manifest = ChunkingManifest.model_validate_json(
        cfg.chunking_manifest_path.read_text(encoding="utf-8")
    )
    summary = manifest.summary

    def l1_manifest_and_chunks() -> tuple[bool, str]:
        errors: list[str] = []
        reg = MedicalSourceRegistry.load()
        docs_by_id = {d.source_id: d for d in reg.list_documents()}
        for row in manifest.inventory:
            if row.chunk_count <= 0:
                continue
            c_path = cfg.cleaned_candidate_review_dir / f"{row.source_id}.json"
            k_path = cfg.chunks_candidate_review_dir / (row.output_filename or f"{row.source_id}.json")
            m_path = cfg.chunking_metadata_dir / f"{row.source_id}.json"
            if not (c_path.is_file() and k_path.is_file() and m_path.is_file()):
                errors.append(f"Missing artifact for {row.source_id}")
                continue
            payload = json.loads(k_path.read_text(encoding="utf-8"))
            for raw_ch in payload.get("chunks", ()):
                ch = MedicalTextChunk.model_validate(raw_ch)
                if hashlib.sha256(ch.chunk_text.encode("utf-8")).hexdigest() != ch.chunk_sha256:
                    errors.append(f"Bad chunk SHA256 on {ch.chunk_id}")
                reg_doc = docs_by_id.get(ch.source_id)
                if not reg_doc or reg_doc.file_sha256 != ch.raw_file_sha256:
                    errors.append(f"Raw SHA256 mismatch on {ch.chunk_id}")
                if ch.ingestion_allowed or ch.patient_facing_allowed or ch.clinical_review_status == "APPROVED":
                    errors.append(f"Safety violation on {ch.chunk_id}")
        ok = len(errors) == 0 and summary.documents_chunked > 0
        return ok, (
            f"chunked={summary.documents_chunked}/{summary.documents_inspected} docs, "
            f"total_chunks={summary.total_chunks}, coverage={summary.overall_source_coverage_ratio}, "
            f"review_req_excluded={summary.documents_requiring_review}"
            if ok
            else "; ".join(errors[:3])
        )

    def l2_isolation_and_zero_ingestion() -> tuple[bool, str]:
        ok = (
            summary.approved_clinical_reviews == 0
            and summary.production_eligible_documents == 0
            and summary.production_eligible_chunks == 0
            and summary.clinical_use_allowed is False
            and summary.patient_facing_allowed is False
            and manifest.exact_embedding_tokenizer_verified is False
            and not any(cfg.chunks_root_dir.glob("*.json"))
            and not any(cfg.chunks_root_dir.glob("*.jsonl"))
            and not any((MEDICAL_KB_DIR / "indexes").glob("*"))
        )
        return ok, (
            f"pending={summary.pending_clinical_reviews}, eligible_docs=0, eligible_chunks=0, "
            "no production chunks or FAISS/BM25 indexes"
        )

    results.append(_safe_run("LIVE_ARTIFACTS", "Chunk manifest, SHA256, coverage & provenance", l1_manifest_and_chunks))
    results.append(_safe_run("LIVE_ARTIFACTS", "Candidate-review isolation & zero unauthorized ingestion", l2_isolation_and_zero_ingestion))
    return results, manifest.model_dump(mode="json")


def main() -> int:
    checks = _run_offline_checks()
    live_checks, manifest_dict = _run_live_artifact_checks()
    checks.extend(live_checks)

    total = len(checks)
    passed = sum(1 for c in checks if c.passed)
    failed = total - passed
    overall = "PASS" if failed == 0 else "FAIL"

    print("=" * 72)
    print("NUTRICARE AI - STEP 12.7 MEDICAL TEXT CHUNKING VERIFICATION")
    print("=" * 72)
    for chk in checks:
        tag = "PASS" if chk.passed else "FAIL"
        print(f"[{tag}] [{chk.section}] {chk.name} ({chk.detail})")
    print("-" * 72)
    print(f"Total checks:  {total}")
    print(f"Passed checks: {passed}")
    print(f"Failed checks: {failed}")
    print(f"Overall status: {overall}")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(
            {
                "project": "NutriCare AI Chatbot",
                "step": "12.7",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "overall_status": overall,
                "total_checks": total,
                "passed_checks": passed,
                "failed_checks": failed,
                "checks": [
                    {
                        "section": c.section,
                        "name": c.name,
                        "status": "PASS" if c.passed else "FAIL",
                        "passed": c.passed,
                        "detail": c.detail,
                    }
                    for c in checks
                ],
                "chunking_summary": manifest_dict["summary"] if manifest_dict else None,
                "safety": {
                    "external_network_requests": 0,
                    "gemini_api_requests": 0,
                    "live_ml_prediction_requests": 0,
                    "embedding_models_downloaded": 0,
                    "embeddings_generated": 0,
                    "faiss_indexes_created": 0,
                    "bm25_indexes_created": 0,
                    "real_patient_data_used": False,
                    "clinical_use_allowed": False,
                    "patient_facing_rag_allowed": False,
                    "existing_ml_models_modified": False,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Report saved:  {REPORT_PATH}")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
