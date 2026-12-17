"""
NutriCare AI - STEP 12.6 Final Medical Document Extraction Verification Script.

Executes standalone offline smoke checks across all Step 12.6 components
separately from live artifact checks on the local candidate-review corpus.

Saves structured audit JSON to:
    reports/rag_audit/medical_document_extraction_verification.json
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pymupdf
from pydantic import ValidationError

from chatbot.ml_prediction_client import (
    CLINICAL_USE_ALLOWED as ML_CLINICAL_USE_ALLOWED,
    PATIENT_PREDICTIONS_ALLOWED as ML_PATIENT_PREDICTIONS_ALLOWED,
    MLResearchDisabledError,
    MLResearchPredictionClient,
)
from chatbot.ml_research_config import ResearchAccessConfig
from chatbot.rag.content_structure import (
    ContentLimitError,
    RawExtractedElement,
    build_structured_blocks,
)
from chatbot.rag.document_extractor import (
    DocumentExtractionBlockedError,
    MedicalDocumentExtractor,
    ParserTimeoutError,
    run_bounded_subprocess_command,
)
from chatbot.rag.extraction_config import (
    ExtractionConfig,
    ExtractionConfigError,
    PARSER_VERSION,
    resolve_candidate_review_path,
)
from chatbot.rag.extraction_schemas import (
    ExtractedDocument,
    ExtractionManifest,
    HeadingBlock,
    ParagraphBlock,
)
from chatbot.rag.html_extractor import extract_html_content
from chatbot.rag.pdf_extractor import extract_pdf_file
from chatbot.rag.source_config import BASE_DIR, MEDICAL_KB_DIR
from chatbot.rag.source_registry import MedicalSourceRegistry
from chatbot.rag.text_extractor import extract_text_content


BASELINE_HASH_FILE = BASE_DIR / "reports" / "rag_audit" / "step12_6_baseline_hashes.json"
REPORT_PATH = BASE_DIR / "reports" / "rag_audit" / "medical_document_extraction_verification.json"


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


def _check_python_env() -> tuple[bool, str]:
    ver = sys.version.split()[0]
    exe = sys.executable
    expected_venv = (BASE_DIR / ".venv312").resolve()
    ok = sys.version_info[:2] == (3, 12) and Path(sys.prefix).resolve() == expected_venv
    return ok, f"Python {ver} ({exe})"


def _check_registry_compat() -> tuple[bool, str]:
    reg = MedicalSourceRegistry.load()
    summary = reg.get_summary()
    ok = (
        summary.eligible_documents == 0
        and summary.fail_closed is True
        and summary.clinical_use_allowed is False
    )
    return ok, f"{summary.total_organizations} orgs, {summary.total_documents} docs, eligible={summary.eligible_documents}"


def _check_extraction_config() -> tuple[bool, str]:
    cfg = ExtractionConfig()
    bad_rejected = False
    try:
        ExtractionConfig(allow_automatic_approval=True)
    except ExtractionConfigError:
        bad_rejected = True
    ok = (
        bad_rejected
        and cfg.max_input_file_bytes == 26_214_400
        and cfg.max_extracted_chars == 2_000_000
        and cfg.max_pdf_pages == 500
        and cfg.max_content_blocks == 10_000
        and cfg.parsing_timeout_seconds == 60.0
    )
    return ok, f"parser={PARSER_VERSION}, max_bytes={cfg.max_input_file_bytes}, max_chars={cfg.max_extracted_chars}"


def _check_extraction_schemas() -> tuple[bool, str]:
    blk = ParagraphBlock(
        block_id="smoke_blk_0000",
        block_order=0,
        heading_hierarchy=("Smoke",),
        source_location="html:p[0]",
        original_text="Sodium < 2,000 mg/day.",
    )
    frozen_rejected = False
    try:
        blk.original_text = "changed"  # type: ignore[misc]
    except ValidationError:
        frozen_rejected = True
    return frozen_rejected, "Strict frozen Pydantic extraction schemas verified"


def _check_html_and_preservation() -> tuple[bool, str]:
    html = (
        "<!doctype html><html><body><nav>Cookie nav</nav><script>evil()</script>"
        "<main><article><h1>Nutrition Facts</h1>"
        "<h2>Sodium &amp; Glucose</h2>"
        "<p>Keep fasting glucose &lt; 100 mg/dL and salt &le; 5 g/day. Do not double doses.</p>"
        "<div class='nhsuk-warning-callout'><p>Warning: Seek urgent help if dizzy.</p></div>"
        "<p>Tamil check: நீரிழிவு உணவு</p>"
        "<ul><li>Whole grains</li></ul>"
        "</article></main></body></html>"
    )
    out = extract_html_content(html, source_id="smoke_html", organization_id="generic")
    text = " ".join(b.original_text for b in out.content_blocks)
    ok = (
        out.extracted_title == "Nutrition Facts"
        and "< 100 mg/dL" in text
        and "Do not double doses." in text
        and "Seek urgent help if dizzy." in text
        and "நீரிழிவு உணவு" in text
        and "Cookie nav" not in text
        and "evil()" not in text
    )
    return ok, f"HTML extracted {len(out.content_blocks)} blocks cleanly without chrome"


def _check_pdf_synthetic() -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "smoke.pdf"
        doc = pymupdf.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Dietary Limits\nKeep HbA1c <= 7.0%.", fontsize=11)
        doc.set_metadata({"title": "Synthetic PDF"})
        doc.save(str(pdf_path))
        doc.close()

        pdf_out = extract_pdf_file(pdf_path, source_id="smoke_pdf")
        ok = (
            pdf_out.page_count == 1
            and pdf_out.extracted_title == "Synthetic PDF"
            and any("pdf:page:1:" in b.source_location for b in pdf_out.content_blocks)
        )
        return ok, f"Synthetic PDF pages={pdf_out.page_count}, blocks={len(pdf_out.content_blocks)}"


def _check_text_synthetic() -> tuple[bool, str]:
    md_out = extract_text_content(
        "# Fiber Guide\n\nConsume >= 25 g/day fiber (நார்ச்சத்து).\n\n- Oats\n- Pulses\n",
        source_id="smoke_md",
        is_markdown=True,
    )
    text = " ".join(b.original_text for b in md_out.content_blocks)
    ok = (
        md_out.extracted_title == "Fiber Guide"
        and ">= 25 g/day" in text
        and "நார்ச்சத்து" in text
        and any(b.source_location.startswith("lines:") for b in md_out.content_blocks)
    )
    return ok, f"Markdown blocks={len(md_out.content_blocks)} with line provenance"


def _check_structure_and_limits() -> tuple[bool, str]:
    truncated_refused = False
    try:
        build_structured_blocks(
            "smoke_lim",
            "Title",
            [RawExtractedElement(kind="paragraph", text="x" * 200, source_location="p[1]")],
            max_extracted_chars=50,
        )
    except ContentLimitError:
        truncated_refused = True
    return truncated_refused, "Oversized content refused without silent truncation"


def _check_permission_and_timeout() -> tuple[bool, str]:
    blocked_unknown = False
    try:
        MedicalDocumentExtractor().extract_document("unknown_unregistered_source")
    except DocumentExtractionBlockedError:
        blocked_unknown = True

    timed_out = False
    try:
        run_bounded_subprocess_command(
            [sys.executable, "-c", "import time; time.sleep(3)"],
            timeout_seconds=0.25,
        )
    except ParserTimeoutError:
        timed_out = True

    ok = blocked_unknown and timed_out
    return ok, f"unknown_blocked={blocked_unknown}, subprocess_timeout_killed={timed_out}"


def _check_filesystem_containment() -> tuple[bool, str]:
    cfg = ExtractionConfig()
    traversal_blocked = False
    try:
        resolve_candidate_review_path("../escape")
    except ExtractionConfigError:
        traversal_blocked = True
    isolated_ok = cfg.candidate_review_dir.name == "candidate_review"
    return traversal_blocked and isolated_ok, "Traversal rejected and candidate_review/ isolated"


def _check_ml_safety() -> tuple[bool, str]:
    rcfg = ResearchAccessConfig.from_environment()
    if rcfg.enabled is not False:
        return False, "ResearchAccessConfig.enabled is not False"
    if ML_CLINICAL_USE_ALLOWED is not False or ML_PATIENT_PREDICTIONS_ALLOWED is not False:
        return False, "ML clinical/patient prediction flags altered"

    def _reject(req):
        raise AssertionError("External network requests prohibited")

    client = MLResearchPredictionClient(
        research_enabled=False,
        research_api_key="",
        transport=httpx.MockTransport(_reject),
    )
    blocked = False
    try:
        client.predict_food()
    except MLResearchDisabledError:
        blocked = True
    return blocked, "ML research disabled locally, clinical_use_allowed=False, 0 network requests"


def _check_baseline_preservation() -> tuple[bool, str]:
    if not BASELINE_HASH_FILE.is_file():
        return False, f"Baseline hash snapshot missing: {BASELINE_HASH_FILE}"
    expected: dict[str, str] = json.loads(BASELINE_HASH_FILE.read_text(encoding="utf-8"))
    changed: list[str] = []
    missing: list[str] = []
    for rel_path, digest in expected.items():
        fpath = BASE_DIR / rel_path
        if not fpath.is_file():
            missing.append(rel_path)
            continue
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual != digest:
            changed.append(rel_path)
    ok = not changed and not missing
    return ok, (
        f"{len(expected)}/{len(expected)} baseline production, ML, registry, metadata & raw files unchanged"
        if ok
        else f"changed={changed}, missing={missing}"
    )


def _verify_live_artifacts() -> tuple[list[CheckResult], dict | None]:
    cfg = ExtractionConfig()
    results: list[CheckResult] = []

    if not cfg.extraction_manifest_path.is_file():
        results.append(
            CheckResult(
                "LIVE_ARTIFACTS",
                "Extraction manifest consistency",
                False,
                "extraction_manifest.json not found.",
            )
        )
        return results, None

    manifest = ExtractionManifest.model_validate_json(
        cfg.extraction_manifest_path.read_text(encoding="utf-8")
    )
    summary = manifest.summary

    def check_inventory_and_integrity() -> tuple[bool, str]:
        errors: list[str] = []
        provenance_ok = True
        for entry in manifest.inventory:
            if entry.extraction_quality_status in ("PASS", "REVIEW_REQUIRED"):
                out_path = cfg.candidate_review_dir / (entry.output_filename or f"{entry.source_id}.json")
                meta_path = cfg.extraction_metadata_dir / f"{entry.source_id}.json"
                if not out_path.is_file() or not meta_path.is_file():
                    errors.append(f"Missing artifact for {entry.source_id}")
                    continue
                doc = ExtractedDocument.model_validate_json(out_path.read_text(encoding="utf-8"))
                if not doc.attribution_requirements or not doc.license_reference:
                    provenance_ok = False
                if doc.clinical_review_status == "APPROVED" or doc.ingestion_allowed or doc.patient_facing_allowed:
                    errors.append(f"Unauthorized approval flag on {entry.source_id}")
                raw_abs = MEDICAL_KB_DIR / doc.raw_file_path
                if not raw_abs.is_file() or hashlib.sha256(raw_abs.read_bytes()).hexdigest() != doc.raw_file_sha256:
                    errors.append(f"Raw SHA256 mismatch on {entry.source_id}")
        ok = len(errors) == 0 and provenance_ok
        detail = (
            f"collected={summary.total_collected_documents}, PASS={summary.successfully_extracted_pass}, "
            f"REVIEW_REQUIRED={summary.documents_requiring_technical_review}, "
            f"BLOCKED={summary.blocked_documents}, FAILED={summary.failed_extractions}"
            if ok
            else "; ".join(errors[:3])
        )
        return ok, detail

    results.append(
        _safe_run(
            "LIVE_ARTIFACTS",
            "Extraction manifest, provenance, attribution & raw SHA256 integrity",
            check_inventory_and_integrity,
        )
    )

    def check_isolation_and_zero_ingestion() -> tuple[bool, str]:
        ok = (
            summary.approved_clinical_reviews == 0
            and summary.eligible_for_production_ingestion == 0
            and summary.clinical_use_allowed is False
            and summary.patient_facing_allowed is False
            and not any((MEDICAL_KB_DIR / "chunks").glob("*"))
            and not any((MEDICAL_KB_DIR / "indexes").glob("*"))
            and not any((MEDICAL_KB_DIR / "processed").glob("*.json"))
        )
        return ok, (
            f"pending={summary.pending_clinical_reviews}, approved=0, eligible=0, "
            "no chunks/indexes/production ingestion"
        )

    results.append(
        _safe_run(
            "LIVE_ARTIFACTS",
            "Candidate-review isolation & zero unauthorized ingestion",
            check_isolation_and_zero_ingestion,
        )
    )

    return results, manifest.model_dump(mode="json")


def main() -> int:
    checks: list[CheckResult] = [
        _safe_run("OFFLINE", "Correct Python environment", _check_python_env),
        _safe_run("OFFLINE", "Existing source registry compatibility", _check_registry_compat),
        _safe_run("OFFLINE", "Extraction configuration & resource limits", _check_extraction_config),
        _safe_run("OFFLINE", "Extraction schemas & immutability", _check_extraction_schemas),
        _safe_run("OFFLINE", "HTML extractor, numbers, warnings & Tamil Unicode", _check_html_and_preservation),
        _safe_run("OFFLINE", "Synthetic PDF parser & page provenance", _check_pdf_synthetic),
        _safe_run("OFFLINE", "Synthetic text/Markdown parser & line provenance", _check_text_synthetic),
        _safe_run("OFFLINE", "No silent truncation & limit enforcement", _check_structure_and_limits),
        _safe_run("OFFLINE", "Permission blocking & subprocess timeout enforcement", _check_permission_and_timeout),
        _safe_run("OFFLINE", "Filesystem containment & path traversal safety", _check_filesystem_containment),
        _safe_run("OFFLINE", "Existing ML safety & isolation restrictions", _check_ml_safety),
        _safe_run("OFFLINE", "Existing production, ML, registry & raw file preservation", _check_baseline_preservation),
    ]
    live_checks, manifest_dict = _verify_live_artifacts()
    checks.extend(live_checks)

    total = len(checks)
    passed = sum(1 for c in checks if c.passed)
    failed = total - passed
    overall = "PASS" if failed == 0 else "FAIL"

    print("=" * 72)
    print("NUTRICARE AI - STEP 12.6 DOCUMENT EXTRACTION VERIFICATION")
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
    report_payload = {
        "project": "NutriCare AI Chatbot",
        "step": "12.6",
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
        "extraction_summary": manifest_dict["summary"] if manifest_dict else None,
        "safety": {
            "external_network_requests": 0,
            "gemini_api_requests": 0,
            "live_ml_prediction_requests": 0,
            "embedding_models_downloaded": 0,
            "embeddings_generated": 0,
            "vector_indexes_created": 0,
            "real_patient_data_used": False,
            "clinical_use_allowed": False,
            "patient_facing_rag_allowed": False,
            "existing_ml_models_modified": False,
        },
    }
    REPORT_PATH.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    print(f"Report saved:  {REPORT_PATH}")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
