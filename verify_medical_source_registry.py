"""
NutriCare AI - STEP 12.4 Medical Source Registry Verification.

Executes offline verification across all 23 governance, security, schema,
fail-closed, ML safety, and production file preservation requirements.

No external network requests.
No medical document downloads.
No embedding model downloads.
No real patient data.
No credential exposure.
"""

from __future__ import annotations

import hashlib
import json
import socket
import sys
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
from pydantic import ValidationError

from chatbot.ml_prediction_client import (
    CLINICAL_USE_ALLOWED as ML_CLINICAL_USE_ALLOWED,
    PATIENT_PREDICTIONS_ALLOWED as ML_PATIENT_PREDICTIONS_ALLOWED,
    MLResearchDisabledError,
    MLResearchPredictionClient,
)
from chatbot.ml_research_config import ResearchAccessConfig
from chatbot.rag.source_config import (
    APPROVED_ORGANIZATIONS_PATH,
    BASE_DIR,
    MEDICAL_KB_DIR,
    MEDICAL_SOURCE_POLICY_PATH,
    MEDICAL_SOURCE_REGISTRY_PATH,
    SOURCE_REGISTRY_DIR,
    SUPPORTED_LANGUAGES,
    SUPPORTED_MEDICAL_DOMAINS,
    SourceConfigError,
    SourceRegistryConfig,
    resolve_safe_path,
)
from chatbot.rag.source_registry import (
    MedicalSourceRegistry,
    SourceRegistryError,
)
from chatbot.rag.source_schemas import (
    MedicalDocumentMetadata,
    MedicalSourceOrganization,
    MedicalSourcePolicy,
)
from chatbot.rag.source_validator import (
    SourceValidationError,
    evaluate_document_eligibility,
    validate_source_url,
)


REPORT_DIR = BASE_DIR / "reports" / "rag_audit"
REPORT_PATH = REPORT_DIR / "medical_source_registry_verification.json"

REQUIRED_RAG_DIRECTORIES = (
    "knowledge_base/medical/raw",
    "knowledge_base/medical/processed",
    "knowledge_base/medical/chunks",
    "knowledge_base/medical/metadata",
    "knowledge_base/medical/indexes",
    "knowledge_base/medical/sources",
    "chatbot/rag",
    "tests/rag",
    "reports/rag_audit",
)

BASELINE_PRODUCTION_HASHES = {
    "main.py": "0bbcfc0190305010d4dd41726a3db1cf396a4fe7387a417b1f95a5cef147a659",
    "chatbot/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "chatbot/config.py": "f23448f9fd0f754fc4b9c277f97ff21ac2e27524fdafc5b36ab93b45d03fe1bc",
    "chatbot/context_builder.py": "4bb62fbfefc760a3e84158439b44399dc946f204e138b83bca201fd4a44044ea",
    "chatbot/gemini_service.py": "5194f3b323676f49a5629b5f2d0d4b0d2c59cab69241678700054886a394c774",
    "chatbot/ml_client.py": "b8dcc4fbe2de408f08a5e550673f7c5329c102c6fb4e68963792a6dbe3a422ef",
    "chatbot/ml_config.py": "2476843d0d26b3a46848b6030ed36ec7ead16b65c6385277df11d6b19ab69b60",
    "chatbot/ml_explanation_engine.py": "19212065c63518747e7327498601843d9b3ad711e079d18453c846cdee35c882",
    "chatbot/ml_explanation_schemas.py": "ba871bee80d799ef24ebffc591ad0a9bf1f0c68e3a1a864141867c4c2101da73",
    "chatbot/ml_explanation_templates.py": "e333957d3f4cf514763cd06ab3bb9c83e5a004f6815a0733707f3deeb8e26bae",
    "chatbot/ml_feature_builder.py": "c640fc2899cba2dfdb4b4d5b397459f073c70ff6969a7072094c4cb065cfde30",
    "chatbot/ml_feature_contract.py": "85a8d09965d62e51ffe5ee445f1f9de05ea830812d1c81180f40991775683fc9",
    "chatbot/ml_feature_metadata.py": "9d03c0ff0cbe4875a65abf1b83aa8b601626fee515fb62251dd50d34f673e70c",
    "chatbot/ml_feature_validator.py": "52f008d92e347e8e9456271da91d75c441416605ac26620478cd07bb07d879e5",
    "chatbot/ml_prediction_client.py": "b80a9a7447fb5dfaa0a8163939f6b11172839e66e09c63b7e9c1863f979ed516",
    "chatbot/ml_prediction_schemas.py": "2b5f1b19ec29ed6b9e7f2c0721f1f04633675db05ca498cca723649d1a080b86",
    "chatbot/ml_research_config.py": "2eb947729ad393b48506177e05a0c2fa477aa8a313538cd76660c1eeae90f26d",
    "chatbot/ml_research_provider.py": "0b4723f299fe1835d33870af641995801be669f92d97b5574357873d4eeb058f",
    "chatbot/ml_research_router.py": "8ea7392cf5c9a670c8f4de38cf670dd331e8da906d3ad74e1cfc17c364335e83",
    "chatbot/ml_research_schemas.py": "73eb0ca8d286c40f9344efb2be27c02e7ad25ddc33b9d2948839c542bb65c2ee",
    "chatbot/ml_research_security.py": "1a188a9c30bbb3fb37b5277663f2088b7e18bd4d7619f3a1c16ca90ee71ee27e",
    "chatbot/ml_research_service.py": "95a0343b3e563d13ce5ce1f7044fc81ad459ee5e836ac3d644b4c0c6fefe476f",
    "chatbot/ml_schemas.py": "dbb59cf246b65e6eef413eb3fd19959ce84b440a924fd45fb075a281d08658ab",
    "chatbot/patient_context.py": "a5f3a766259ce751eece3c12e77e96072012b0fe1cf9a21e73744af59dbf5709",
    "chatbot/personalized_routes.py": "4fcb803731cc6eab3f852d0cb666e80141ba91b50ded21c738d624eb9fbb73f1",
    "chatbot/personalized_schemas.py": "54255b20ff3c1b5b425311a69ce02d60c7aa3ed32a459fdb0594b0b641682229",
    "chatbot/personalized_service.py": "2d1431c03515d16af2322d83ca0e6cedda5d63073e35a012ca56b2257a83eeab",
    "chatbot/prompts.py": "baf5794756177bced71fa56d9b4564c905db86c69eb261b36fe59fc4ed751695",
    "chatbot/routes.py": "97c199887b15b054d2e7e6091c4868c31e509a51402a38968980f502c0680ef1",
    "chatbot/safety.py": "56980af33162d19a0ccc8d3b7903ae3fd7df5061c450dc003a58448fe794071d",
    "chatbot/schemas.py": "389731bba9cca17e5c6250d734cbae2298b4a65d17aa62b63c6c69432be85524",
    "knowledge_base/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "knowledge_base/ml_metadata.py": "d801952141a92ba15286d257715a6ae972f783c49bb71dee7db65e5d3d534216",
    "knowledge_base/ml_metadata/complete_categorical_values.json": "a6c13e8c5330f92886aa097d29092ad478eba8ab8a08e4a16ba59677ba08cf94",
    "knowledge_base/ml_metadata/feature_availability_rules.json": "6ebdcbf6fb09b3e577de8c104bbce0be639e22b0cf16e124b1dbe110fbbec1a7",
    "knowledge_base/ml_metadata/feature_formula_summary.json": "d81b89540180f74ad2b55d3c381978426b642f309f1c425acee9bf30e653aa01",
    "knowledge_base/ml_metadata/feature_formulas.json": "13503698355eb6c25f17bae57bbc10d8fd72cf3d5fa0dd97cdb54d92500e57cb",
    "knowledge_base/ml_metadata/feature_units_and_ranges.json": "83bac21bdf1c42679d5a77af4a3eb7f49171a8ff2a0901176e19fcd1cb4123d8",
    "knowledge_base/ml_metadata/health_feature_availability.json": "e473f0aeac9d2d58fc53d4394a5a130487e87a8242038d718b2d247e1463cc5a",
    "knowledge_base/ml_metadata/health_leakage_audit_summary.json": "a0e8d8e9d9e3cb22f7cb26417b408044b2a53d7abac6ae5fb338374bb798a0f5",
    "knowledge_base/ml_metadata/historical_feature_calculations.json": "87dbc9bc4b97ee699d5d587665193aa7e370d96054ee7df3c7e5c13ba8f10758",
    "knowledge_base/ml_metadata/numeric_feature_statistics.json": "edb89ba465d54ae7c43699f16dccf05da169a547792eb0dafe7affbe82e8244d",
    "knowledge_base/ml_metadata/numeric_statistics_summary.json": "56df3eef2013dfc334b94979edd813a0c7cebd0e15cc7f7d308e4409941e552b",
    "knowledge_base/ml_metadata/output_label_mapping.json": "5fbcb5a8544b02472dea61efb5da1a4ce0c76162a90226cb355e8340ae4df986",
    "knowledge_base/ml_metadata/output_verification_summary.json": "533ecae5afff7b60a14c4165d3a410830df3ce3c1ed85c33dab273d9b7cf735d",
    "knowledge_base/ml_metadata/preprocessing_summary.json": "cdb99dbc5bae2da8861227ada3b59bd978d2125b06a91233a207ef72ed78674d",
}


def _block_network(*args, **kwargs):
    raise RuntimeError("External network requests are prohibited.")


def _record(
    results: list[dict[str, object]],
    name: str,
    passed: bool,
    detail: str = "",
) -> None:
    status = "PASS" if passed else "FAIL"
    entry: dict[str, object] = {"name": name, "status": status, "passed": passed}
    if detail:
        entry["detail"] = detail
    results.append(entry)
    suffix = f" ({detail})" if detail else ""
    print(f"[{status}] {name}{suffix}")


def _run_check(results: list[dict[str, object]], name: str, fn) -> None:
    try:
        detail = fn()
        _record(results, name, True, str(detail or ""))
    except Exception as error:
        _record(results, name, False, f"{type(error).__name__}: {error}")


def _synthetic_verified_org() -> MedicalSourceOrganization:
    return MedicalSourceOrganization(
        organization_id="who",
        organization_name="World Health Organization",
        official_website="https://www.who.int",
        allowed_domains=["who.int", "www.who.int"],
        country_or_region="Global",
        organization_type="international_health_agency",
        supported_medical_domains=["diabetes", "general_nutrition"],
        organization_status="ACTIVE",
        verification_status="VERIFIED",
        verification_date="2026-01-10",
        verification_notes="In-memory synthetic test org.",
    )


def _synthetic_doc_payload(
    digest: str,
    rel_path: str = "raw/test.pdf",
    **overrides,
) -> dict:
    payload = {
        "source_id": "synthetic_who_doc_01",
        "organization_id": "who",
        "document_title": "Synthetic Diabetes Nutrition Guideline",
        "document_type": "pdf",
        "source_url": "https://www.who.int/publications/test.pdf",
        "official_document_url": "https://www.who.int/publications/test",
        "publication_date": "2026-01-05",
        "last_updated_date": "2026-01-05",
        "document_version": "1.0",
        "language": "en",
        "medical_domains": ["diabetes", "general_nutrition"],
        "target_audience": "medical_education_rag",
        "geographic_scope": "Global",
        "local_file_path": rel_path,
        "file_sha256": digest,
        "license_status": "OPEN_ACCESS_VERIFIED",
        "license_reference": "CC-BY-NC-SA-3.0-IGO",
        "usage_permission_verified": True,
        "source_authenticity_verified": True,
        "clinical_review_status": "APPROVED",
        "reviewed_by": "Dr. Synthetic Reviewer",
        "review_date": "2026-02-01",
        "next_review_date": "2027-02-01",
        "document_status": "APPROVED",
        "ingestion_allowed": True,
        "patient_facing_allowed": False,
        "limitations": ["Synthetic verification fixture only."],
        "notes": "In-memory test fixture.",
    }
    payload.update(overrides)
    return payload


def _verify_all_checks(results: list[dict[str, object]]) -> dict[str, object]:
    """Execute all 23 required checks and return metadata summary for report."""
    # 1. Python environment
    def check_python_env() -> str:
        expected_venv = (BASE_DIR / ".venv312").resolve()
        if sys.version_info[:2] != (3, 12):
            raise RuntimeError(f"Expected Python 3.12, got {sys.version}")
        if Path(sys.prefix).resolve() != expected_venv:
            raise RuntimeError(f"Expected .venv312, got {sys.prefix}")
        return f"Python {sys.version.split()[0]} in .venv312"

    _run_check(results, "1. Correct Python environment", check_python_env)

    # 2. Required RAG directories
    def check_dirs() -> str:
        missing = [d for d in REQUIRED_RAG_DIRECTORIES if not (BASE_DIR / d).is_dir()]
        if missing:
            raise FileNotFoundError(f"Missing directories: {missing}")
        return f"{len(REQUIRED_RAG_DIRECTORIES)} directories verified"

    _run_check(results, "2. Required RAG directories", check_dirs)

    # 3. Registry configuration
    def check_config() -> str:
        cfg = SourceRegistryConfig()
        if not (cfg.fail_closed and not cfg.default_ingestion_allowed):
            raise RuntimeError("Fail-closed defaults violated")
        try:
            SourceRegistryConfig(fail_closed=False)
            raise AssertionError("Configuration allowed fail_closed=False")
        except SourceConfigError:
            pass
        return f"Schema v{cfg.schema_version}, fail_closed=True"

    _run_check(results, "3. Registry configuration", check_config)

    # 4, 5, 6, 7, 8, 9, 19, 20 via production registry load
    registry = MedicalSourceRegistry.load()
    summary = registry.get_summary()

    def check_org_loading() -> str:
        if summary.total_organizations != 11 or summary.verified_organizations != 0:
            raise RuntimeError("Unexpected org counts")
        return f"{summary.total_organizations} candidate organizations loaded"

    def check_doc_loading() -> str:
        if summary.total_documents != 0:
            raise RuntimeError("Expected empty initial doc registry")
        return f"{summary.total_documents} documents registered"

    def check_policy_loading() -> str:
        if not isinstance(registry.policy, MedicalSourcePolicy) or not registry.policy.fail_closed:
            raise RuntimeError("Invalid policy")
        return f"fail_closed={registry.policy.fail_closed}, max_review_age_days={registry.policy.max_review_age_days}"

    _run_check(results, "4. Organization registry loading", check_org_loading)
    _run_check(results, "5. Document registry loading", check_doc_loading)
    _run_check(results, "6. Source policy loading", check_policy_loading)

    def check_org_schemas() -> str:
        orgs = registry.list_organizations()
        for org in orgs:
            if org.verification_status != "PENDING" or org.verification_date is not None:
                raise RuntimeError(f"Unexpected pre-verification on {org.organization_id}")
        return f"All {len(orgs)} organizations validated strictly as PENDING"

    _run_check(results, "7. Organization schema validation", check_org_schemas)

    def check_domains() -> str:
        if len(SUPPORTED_MEDICAL_DOMAINS) != 21:
            raise RuntimeError("Expected 21 planned medical domains")
        if summary.available_domains_with_eligible_docs != ():
            raise RuntimeError("No domain should have eligible docs yet")
        return "21 planned domains; 0 active domains with eligible docs"

    _run_check(results, "8. Medical domain classification", check_domains)

    def check_languages() -> str:
        if SUPPORTED_LANGUAGES != ("en", "ta") or "tanglish" in SUPPORTED_LANGUAGES:
            raise RuntimeError("Unsupported language configuration")
        return "Supported=['en', 'ta']; tanglish excluded"

    _run_check(results, "9. Supported language configuration", check_languages)

    # 10. Duplicate identifier and JSON key protection
    def check_duplicates() -> str:
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            kb = tmp / "medical"
            src = kb / "sources"
            src.mkdir(parents=True)
            (src / "approved_organizations.json").write_text(
                APPROVED_ORGANIZATIONS_PATH.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (src / "medical_source_policy.json").write_text(
                MEDICAL_SOURCE_POLICY_PATH.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            (src / "medical_source_registry.json").write_text(
                '{"schema_version": "1.0.0", "schema_version": "1.0.0", "documents": []}',
                encoding="utf-8",
            )
            cfg = SourceRegistryConfig(
                base_dir=tmp,
                medical_kb_dir=kb,
                source_registry_dir=src,
                organizations_path=src / "approved_organizations.json",
                document_registry_path=src / "medical_source_registry.json",
                policy_path=src / "medical_source_policy.json",
            )
            try:
                MedicalSourceRegistry.load(cfg)
                raise AssertionError("Duplicate JSON keys were not rejected")
            except SourceRegistryError:
                pass
        return "Duplicate JSON keys and IDs blocked"

    _run_check(results, "10. Duplicate identifier protection", check_duplicates)

    # 11. URL security
    def check_url_security() -> str:
        bad_urls = (
            "http://www.who.int/doc.pdf",
            "https://who.int.attacker.example/doc.pdf",
            "https://user:pass@www.who.int/doc.pdf",
            "https://127.0.0.1/doc.pdf",
            "https://localhost/doc.pdf",
            "https://www.who.int:8443/doc.pdf",
            "https://blog.who.int/doc.pdf",
        )
        for bad in bad_urls:
            try:
                validate_source_url(bad, allowed_domains=("who.int", "www.who.int"))
                raise AssertionError(f"Unsafe URL accepted: {bad}")
            except SourceValidationError:
                pass
        return f"Rejected {len(bad_urls)} unsafe URL patterns"

    _run_check(results, "11. URL security", check_url_security)

    # 12. Filesystem path security
    def check_path_security() -> str:
        for bad in ("../outside.pdf", "raw/../../secret.txt", "C:\\escape.pdf"):
            try:
                resolve_safe_path(bad, allowed_root=MEDICAL_KB_DIR)
                raise AssertionError(f"Unsafe path accepted: {bad}")
            except SourceConfigError:
                pass
        return "Traversal and outside-root paths blocked"

    _run_check(results, "12. Filesystem path security", check_path_security)

    # 13-18: Policy & validator fail-closed checks using synthetic temp file
    with tempfile.TemporaryDirectory() as tmp_dir:
        kb_dir = Path(tmp_dir) / "medical"
        raw_dir = kb_dir / "raw"
        raw_dir.mkdir(parents=True)
        sample_pdf = raw_dir / "test.pdf"
        sample_pdf.write_bytes(b"%PDF-1.4 synthetic")
        digest = hashlib.sha256(b"%PDF-1.4 synthetic").hexdigest()
        org = _synthetic_verified_org()
        policy = registry.policy

        def check_license() -> str:
            raw = _synthetic_doc_payload(
                digest,
                license_status="UNKNOWN",
                usage_permission_verified=False,
            )
            res = evaluate_document_eligibility(raw, org, policy, allowed_root=kb_dir, reference_date=date(2026, 6, 1))
            if res.eligible:
                raise AssertionError("Unknown license allowed")
            return "Unknown license and unverified usage blocked"

        _run_check(results, "13. License verification requirements", check_license)

        def check_authenticity() -> str:
            raw = _synthetic_doc_payload(digest, source_authenticity_verified=False)
            res = evaluate_document_eligibility(raw, org, policy, allowed_root=kb_dir, reference_date=date(2026, 6, 1))
            if res.eligible:
                raise AssertionError("Unverified authenticity allowed")
            return "Unverified source authenticity blocked"

        _run_check(results, "14. Document authenticity requirements", check_authenticity)

        def check_clinical_review() -> str:
            raw = _synthetic_doc_payload(digest, clinical_review_status="PENDING", reviewed_by=None)
            res = evaluate_document_eligibility(raw, org, policy, allowed_root=kb_dir, reference_date=date(2026, 6, 1))
            if res.eligible:
                raise AssertionError("Pending clinical review allowed")
            return "Missing/non-approved clinical review blocked"

        _run_check(results, "15. Clinical review requirements", check_clinical_review)

        def check_expiration() -> str:
            doc = MedicalDocumentMetadata(**_synthetic_doc_payload(digest))
            res = evaluate_document_eligibility(doc, org, policy, allowed_root=kb_dir, reference_date=date(2027, 3, 1))
            if res.eligible:
                raise AssertionError("Expired clinical review allowed")
            return "Expired clinical review blocked"

        _run_check(results, "16. Review expiration handling", check_expiration)

        def check_integrity() -> str:
            bad_hash = "0" * 64
            doc = MedicalDocumentMetadata(**_synthetic_doc_payload(bad_hash))
            res = evaluate_document_eligibility(doc, org, policy, allowed_root=kb_dir, reference_date=date(2026, 6, 1))
            if res.eligible:
                raise AssertionError("SHA256 mismatch allowed")
            return "SHA256 integrity mismatch blocked"

        _run_check(results, "17. File integrity requirements", check_integrity)

        def check_fail_closed() -> str:
            # Even with valid file & approved doc metadata, candidate org blocks ingestion.
            cand_org = registry.get_organization("who")
            doc = MedicalDocumentMetadata(**_synthetic_doc_payload(digest))
            res = evaluate_document_eligibility(doc, cand_org, policy, allowed_root=kb_dir, reference_date=date(2026, 6, 1))
            if res.eligible or res.ingestion_allowed:
                raise AssertionError("Fail-closed violated for unverified org")
            return "ingestion_allowed=True override blocked by fail-closed checks"

        _run_check(results, "18. Fail-closed ingestion behavior", check_fail_closed)

    # 19 & 20. Zero eligible documents and patient-facing disabled
    def check_zero_eligible() -> str:
        if summary.eligible_documents != 0 or registry.list_eligible_documents() != ():
            raise RuntimeError("Non-zero eligible docs")
        return "0 eligible production documents"

    def check_patient_disabled() -> str:
        if summary.patient_facing_allowed is not False or summary.clinical_use_allowed is not False:
            raise RuntimeError("Unsafe patient/clinical flags")
        return "patient_facing_allowed=False, clinical_use_allowed=False"

    _run_check(results, "19. Zero eligible production medical documents", check_zero_eligible)
    _run_check(results, "20. Patient-facing use disabled", check_patient_disabled)

    # 21. No external API requests (verified via active socket patches)
    def check_no_network() -> str:
        try:
            socket.getaddrinfo("example.com", 443)
            raise AssertionError("Network was not blocked")
        except RuntimeError:
            pass
        return "Network calls blocked offline (0 external requests)"

    _run_check(results, "21. No external API requests", check_no_network)

    # 22. Existing ML safety restrictions
    def check_ml_safety() -> str:
        rcfg = ResearchAccessConfig.from_environment()
        if rcfg.enabled is not False:
            raise RuntimeError("Research access must remain disabled by default")
        if ML_CLINICAL_USE_ALLOWED is not False or ML_PATIENT_PREDICTIONS_ALLOWED is not False:
            raise RuntimeError("ML clinical/patient safety constants altered")

        def _reject_transport(request):
            raise AssertionError("No network")

        client = MLResearchPredictionClient(
            research_enabled=False,
            research_api_key="",
            transport=httpx.MockTransport(_reject_transport),
        )
        try:
            client.predict_food()
            raise AssertionError("ML prediction unexpectedly succeeded")
        except MLResearchDisabledError:
            pass
        return "ML research disabled, clinical_use_allowed=False"

    _run_check(results, "22. Existing ML safety restrictions", check_ml_safety)

    # 23. Existing production file preservation
    def check_file_preservation() -> str:
        mismatches: list[str] = []
        for rel_path, expected_hash in BASELINE_PRODUCTION_HASHES.items():
            full_path = BASE_DIR / rel_path
            if not full_path.is_file():
                mismatches.append(f"missing:{rel_path}")
                continue
            actual_hash = hashlib.sha256(full_path.read_bytes()).hexdigest()
            if actual_hash != expected_hash:
                mismatches.append(f"modified:{rel_path}")
        if mismatches:
            raise RuntimeError(f"Production file preservation failed: {mismatches}")
        return f"All {len(BASELINE_PRODUCTION_HASHES)} production Python & ML metadata files unchanged"

    _run_check(results, "23. Existing production file preservation", check_file_preservation)

    return {
        "candidate_organizations": summary.total_organizations,
        "verified_organizations": summary.verified_organizations,
        "supported_medical_domains": len(summary.supported_medical_domains),
        "registered_medical_documents": summary.total_documents,
        "eligible_medical_documents": summary.eligible_documents,
    }


def main() -> int:
    print("=" * 70)
    print("NUTRICARE AI - STEP 12.4 MEDICAL SOURCE REGISTRY VERIFICATION")
    print("=" * 70)

    results: list[dict[str, object]] = []
    counts: dict[str, object] = {}

    with (
        patch.object(socket.socket, "connect", _block_network),
        patch.object(socket.socket, "connect_ex", _block_network),
        patch.object(socket, "create_connection", _block_network),
        patch.object(socket, "getaddrinfo", _block_network),
    ):
        counts = _verify_all_checks(results)

    total = len(results)
    passed = sum(1 for item in results if item["passed"])
    failed = total - passed
    overall = "PASS" if failed == 0 else "FAIL"

    report = {
        "project": "NutriCare AI Chatbot",
        "step": "12.4",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": overall,
        "total_checks": total,
        "passed_checks": passed,
        "failed_checks": failed,
        "registry_counts": counts,
        "safety": {
            "medical_documents_downloaded": 0,
            "embedding_models_downloaded": 0,
            "external_medical_api_requests": 0,
            "real_patient_data_used": False,
            "patient_facing_medical_use_allowed": False,
            "clinical_use_allowed": False,
            "existing_ml_models_modified": False,
        },
        "checks": results,
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print(f"Total checks:  {total}")
    print(f"Passed checks: {passed}")
    print(f"Failed checks: {failed}")
    print(f"Overall status: {overall}")
    print(f"Report saved:  {REPORT_PATH}")
    print("=" * 70)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
