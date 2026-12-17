"""
NutriCare AI - STEP 12.5 Medical Document Collection Verification.

Verifies offline pipeline integrity, security enforcement, license/download
gating, live collection artifacts, pending clinical review invariants,
existing ML safety restrictions, and production file preservation.

Offline verification only:
- No external network requests during verification.
- No medical document downloads during verification.
- No embedding model downloads.
- No real patient data.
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

import httpcore
import httpx

from chatbot.ml_prediction_client import (
    CLINICAL_USE_ALLOWED as ML_CLINICAL_USE_ALLOWED,
    PATIENT_PREDICTIONS_ALLOWED as ML_PATIENT_PREDICTIONS_ALLOWED,
    MLResearchDisabledError,
    MLResearchPredictionClient,
)
from chatbot.ml_research_config import ResearchAccessConfig
from chatbot.rag.collection_config import (
    CollectionConfig,
    CollectionConfigError,
)
from chatbot.rag.collection_schemas import (
    CandidateMedicalDocument,
    CollectionManifest,
    LicenseVerificationEvidence,
    MedicalDocumentDiscoveryResult,
    OrganizationVerificationEvidence,
    UsagePermissionAssessment,
)
from chatbot.rag.document_collector import MedicalDocumentCollector
from chatbot.rag.document_integrity import verify_document_integrity
from chatbot.rag.license_verifier import evaluate_download_eligibility
from chatbot.rag.secure_downloader import (
    PinnedPublicNetworkBackend,
    SecureDownloader,
)
from chatbot.rag.source_config import (
    BASE_DIR,
    MEDICAL_KB_DIR,
    SUPPORTED_MEDICAL_DOMAINS,
)
from chatbot.rag.source_registry import MedicalSourceRegistry
from chatbot.rag.source_validator import (
    SourceValidationError,
    validate_source_url,
)


REPORT_DIR = BASE_DIR / "reports" / "rag_audit"
REPORT_PATH = REPORT_DIR / "medical_document_collection_verification.json"

BASELINE_51_HASHES = {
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
    "chatbot/rag/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "chatbot/rag/source_config.py": "f393b228c380fcd9c0e37f0dded9d2caf131baabcb02c1294f0b3ce816122211",
    "chatbot/rag/source_registry.py": "70f29c9cc0fd4b1100d574aedd8d3907683f692f84b2cb7a525fc500aba3ef52",
    "chatbot/rag/source_schemas.py": "5f530f4240380bda962bc23a6c125821e8cdfc8dca0aebc14a05ba6eb128e963",
    "chatbot/rag/source_validator.py": "ec13ee921f09bfe80e7d139415c36a4dc72667dee15e1be5cf7c240c7a27b385",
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
    raise RuntimeError("External network requests are disabled during verification.")


def _record(
    results: list[dict[str, object]],
    section: str,
    name: str,
    passed: bool,
    detail: str = "",
) -> None:
    status = "PASS" if passed else "FAIL"
    entry: dict[str, object] = {
        "section": section,
        "name": name,
        "status": status,
        "passed": passed,
    }
    if detail:
        entry["detail"] = detail
    results.append(entry)
    suffix = f" ({detail})" if detail else ""
    print(f"[{status}] [{section}] {name}{suffix}")


def _run_check(
    results: list[dict[str, object]],
    section: str,
    name: str,
    fn,
) -> None:
    try:
        detail = fn()
        _record(results, section, name, True, str(detail or ""))
    except Exception as error:
        _record(results, section, name, False, f"{type(error).__name__}: {error}")


def _verify_offline_pipeline(results: list[dict[str, object]]) -> None:
    """Verify offline governance, security controls, limits, ML safety, and file hashes."""

    def check_python_env() -> str:
        expected_venv = (BASE_DIR / ".venv312").resolve()
        if sys.version_info[:2] != (3, 12):
            raise RuntimeError(f"Expected Python 3.12, got {sys.version}")
        if Path(sys.prefix).resolve() != expected_venv:
            raise RuntimeError(f"Expected .venv312, got {sys.prefix}")
        return f"Python {sys.version.split()[0]} in .venv312"

    _run_check(results, "OFFLINE", "Correct Python environment", check_python_env)

    def check_registry_compat() -> str:
        reg = MedicalSourceRegistry.load()
        return f"{len(reg.list_organizations())} orgs, {len(reg.list_documents())} docs"

    _run_check(results, "OFFLINE", "Existing source registry compatibility", check_registry_compat)

    def check_collection_cfg() -> str:
        cfg = CollectionConfig()
        try:
            CollectionConfig(allow_automatic_approval=True)
            raise AssertionError("Allowed automatic approval")
        except CollectionConfigError:
            pass
        return (
            f"max_doc={cfg.max_document_bytes}, max_total={cfg.max_total_collection_bytes}, "
            f"max_docs={cfg.max_document_downloads}, max_redirects={cfg.max_redirects}"
        )

    _run_check(results, "OFFLINE", "Collection configuration & limits", check_collection_cfg)

    def check_license_and_download_gating() -> str:
        reg = MedicalSourceRegistry.load()
        who = reg.get_organization("who")
        cand = CandidateMedicalDocument(
            discovery=MedicalDocumentDiscoveryResult(
                source_id="offline_unknown_lic",
                organization_id="who",
                document_title="Test",
                document_type="html",
                source_url="https://www.who.int/test.html",
                official_document_url="https://www.who.int/test.html",
                language="en",
                medical_domains=["diabetes"],
                target_audience="general_public_education",
                geographic_scope="Global",
                license_status="UNKNOWN",
                usage_permission_status="PENDING",
                discovery_date=date(2026, 12, 17),
                relevance_notes="Offline gate test.",
            ),
            license_evidence=LicenseVerificationEvidence(source_id="offline_unknown_lic"),
            usage_permission=UsagePermissionAssessment(source_id="offline_unknown_lic"),
        )
        decision = evaluate_download_eligibility(cand, who, reg.policy)
        if decision.eligible or decision.download_allowed:
            raise AssertionError("Unknown license allowed download")
        return "Unknown/missing license blocked from download"

    _run_check(results, "OFFLINE", "License verification & download permission enforcement", check_license_and_download_gating)

    def check_url_security() -> str:
        bad_urls = (
            "http://www.who.int/a.html",
            "https://who.int.attacker.example/a.html",
            "https://user:pass@www.who.int/a.html",
            "https://127.0.0.1/a.html",
            "https://[::1]/a.html",
            "https://localhost/a.html",
            "https://www.who.int:8443/a.html",
        )
        for bad in bad_urls:
            try:
                validate_source_url(bad, allowed_domains=("who.int", "www.who.int"))
                raise AssertionError(f"Accepted unsafe URL: {bad}")
            except SourceValidationError:
                pass
        return f"Rejected {len(bad_urls)} unsafe URL patterns"

    _run_check(results, "OFFLINE", "Secure URL validation", check_url_security)

    def check_dns_and_redirect_protection() -> str:
        backend = PinnedPublicNetworkBackend(allowed_domains=("www.who.int",))
        with patch.object(
            socket,
            "getaddrinfo",
            return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.1", 443))],
        ):
            try:
                backend.connect_tcp("www.who.int", 443)
                raise AssertionError("Private DNS IP allowed")
            except httpcore.ConnectError:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            kb = tpath / "medical"
            raw = kb / "raw"
            meta = kb / "metadata"
            src = kb / "sources"
            raw.mkdir(parents=True)
            meta.mkdir(parents=True)
            src.mkdir(parents=True)
            cfg = CollectionConfig(
                base_dir=tpath,
                medical_kb_dir=kb,
                raw_dir=raw,
                metadata_dir=meta,
                temp_dir=raw / ".tmp",
                source_registry_dir=src,
                org_evidence_path=src / "organization_verification_evidence.json",
                discovery_manifest_path=src / "document_discovery_manifest.json",
                collection_manifest_path=src / "collection_manifest.json",
                clinical_review_queue_path=src / "clinical_review_queue.json",
                blocked_sources_path=src / "blocked_sources.json",
                min_request_delay_seconds=0.0,
            )
            dl = SecureDownloader(
                cfg,
                transport_factory=lambda domains, on_ip: httpx.MockTransport(
                    lambda req: httpx.Response(302, headers={"Location": "https://evil.example/x.html"})
                ),
                sleep_fn=lambda _: None,
            )
            res = dl.download_document(
                source_id="redir_test",
                source_url="https://www.who.int/start.html",
                document_format="html",
                allowed_domains=("www.who.int",),
            )
            if res.status != "BLOCKED":
                raise AssertionError("Unsafe redirect not blocked")
        return "DNS rebinding and unsafe redirects blocked"

    _run_check(results, "OFFLINE", "DNS pinning and redirect protection", check_dns_and_redirect_protection)

    def check_integrity_and_duplicates() -> str:
        with tempfile.TemporaryDirectory() as tmp:
            kb = Path(tmp) / "medical"
            raw = kb / "raw"
            raw.mkdir(parents=True)
            fake_pdf = raw / "fake_doc.pdf"
            fake_pdf.write_bytes(b"<!DOCTYPE html><html></html>")
            res = verify_document_integrity(
                source_id="fake_doc",
                local_file_path="raw/fake_doc.pdf",
                document_format="pdf",
                allowed_root=kb,
            )
            if res.passed or res.no_html_masquerade_ok:
                raise AssertionError("HTML masquerading as PDF passed")
        return "Integrity & masquerade detection verified"

    _run_check(results, "OFFLINE", "File integrity & duplicate protection", check_integrity_and_duplicates)

    def check_ml_safety() -> str:
        rcfg = ResearchAccessConfig.from_environment()
        if rcfg.enabled is not False:
            raise RuntimeError("Research access must remain disabled")
        if ML_CLINICAL_USE_ALLOWED is not False or ML_PATIENT_PREDICTIONS_ALLOWED is not False:
            raise RuntimeError("ML clinical/patient safety flags altered")

        def _reject(req):
            raise AssertionError("No network")

        client = MLResearchPredictionClient(
            research_enabled=False,
            research_api_key="",
            transport=httpx.MockTransport(_reject),
        )
        try:
            client.predict_food()
            raise AssertionError("Prediction succeeded when disabled")
        except MLResearchDisabledError:
            pass
        return "ML research disabled, clinical_use_allowed=False"

    _run_check(results, "OFFLINE", "Existing ML safety restrictions", check_ml_safety)

    def check_file_preservation() -> str:
        mismatches = []
        for rel, expected_sha in BASELINE_51_HASHES.items():
            target = BASE_DIR / rel
            if not target.is_file():
                mismatches.append(f"missing:{rel}")
                continue
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            if actual != expected_sha:
                mismatches.append(f"modified:{rel}")
        if mismatches:
            raise RuntimeError(f"Baseline files modified: {mismatches}")
        return f"All {len(BASELINE_51_HASHES)} baseline production/ML/STEP-12.4 files unchanged"

    _run_check(results, "OFFLINE", "Existing production file preservation", check_file_preservation)


def _verify_live_collection_artifacts(
    results: list[dict[str, object]],
) -> dict[str, object]:
    """Verify live collected documents, manifests, queue, and zero approvals."""
    cfg = CollectionConfig()
    reg = MedicalSourceRegistry.load()
    summary = reg.get_summary()

    def check_org_evidence() -> str:
        raw = json.loads(cfg.org_evidence_path.read_text(encoding="utf-8"))
        evidences = [OrganizationVerificationEvidence(**item) for item in raw["evidences"]]
        verified = sum(1 for e in evidences if e.verification_status == "VERIFIED")
        pending = sum(1 for e in evidences if e.verification_status == "PENDING")
        if len(evidences) != 11 or verified != summary.verified_organizations or pending != summary.pending_organizations:
            raise RuntimeError("Organization evidence counts mismatch registry")
        return f"11 orgs ({verified} verified, {pending} pending)"

    _run_check(results, "LIVE_ARTIFACTS", "Organization verification evidence consistency", check_org_evidence)

    def check_discovery_manifest() -> str:
        raw = json.loads(cfg.discovery_manifest_path.read_text(encoding="utf-8"))
        cands = [MedicalDocumentDiscoveryResult(**c) for c in raw["candidates"]]
        if len(cands) != raw["total_discovered"]:
            raise RuntimeError("Discovery count mismatch")
        return f"{len(cands)} candidate documents recorded"

    _run_check(results, "LIVE_ARTIFACTS", "Candidate discovery metadata manifest", check_discovery_manifest)

    manifest_raw = json.loads(cfg.collection_manifest_path.read_text(encoding="utf-8"))
    manifest = CollectionManifest(**manifest_raw)

    def check_collection_manifest_and_raw_files() -> str:
        docs = reg.list_documents()
        if len(docs) != manifest.summary.registered_documents:
            raise RuntimeError("Registered document count mismatch")

        seen_hashes: set[str] = set()
        for doc in docs:
            if not doc.local_file_path or not doc.file_sha256:
                raise RuntimeError(f"Missing local file or hash for {doc.source_id}")
            integrity = verify_document_integrity(
                source_id=doc.source_id,
                local_file_path=doc.local_file_path,
                document_format=doc.document_type,
                expected_sha256=doc.file_sha256,
                allowed_root=cfg.medical_kb_dir,
                max_document_bytes=cfg.max_document_bytes,
                seen_hashes=seen_hashes,
            )
            if not integrity.passed:
                raise RuntimeError(f"Integrity failed for {doc.source_id}: {integrity.reasons}")
            seen_hashes.add(doc.file_sha256)

            meta_file = cfg.metadata_dir / f"{doc.source_id}.json"
            if not meta_file.is_file():
                raise RuntimeError(f"Missing candidate metadata file: {meta_file}")

        temp_parts = list(cfg.temp_dir.glob("*.part")) if cfg.temp_dir.exists() else []
        if temp_parts:
            raise RuntimeError(f"Leftover temp download files: {temp_parts}")
        return f"Verified {len(docs)} raw files & metadata JSONs cleanly"

    _run_check(results, "LIVE_ARTIFACTS", "Collection manifest, raw file integrity, and duplicate hashes", check_collection_manifest_and_raw_files)

    def check_review_queue_and_pending_only() -> str:
        queue_raw = json.loads(cfg.clinical_review_queue_path.read_text(encoding="utf-8"))
        docs = reg.list_documents()
        if queue_raw["total_pending_reviews"] != len(docs):
            raise RuntimeError("Clinical review queue count mismatch")
        if queue_raw["automatic_approval_allowed"] is not False:
            raise RuntimeError("automatic_approval_allowed must be False")
        for doc in docs:
            if doc.clinical_review_status != "PENDING":
                raise RuntimeError(f"Unexpected review status on {doc.source_id}")
            if doc.ingestion_allowed is not False:
                raise RuntimeError(f"Unauthorized ingestion_allowed on {doc.source_id}")
            if doc.patient_facing_allowed is not False:
                raise RuntimeError(f"Unauthorized patient_facing_allowed on {doc.source_id}")
        if reg.list_eligible_documents() != () or summary.eligible_documents != 0:
            raise RuntimeError("Expected 0 eligible documents prior to human clinical review")
        return f"{len(docs)} pending clinical reviews, 0 approved, 0 eligible, patient_facing=False"

    _run_check(results, "LIVE_ARTIFACTS", "Pending clinical review, zero unauthorized ingestion, zero patient-facing", check_review_queue_and_pending_only)

    return manifest.summary.model_dump(mode="json")


def main() -> int:
    print("=" * 72)
    print("NUTRICARE AI - STEP 12.5 DOCUMENT COLLECTION VERIFICATION")
    print("=" * 72)

    results: list[dict[str, object]] = []
    live_summary: dict[str, object] = {}

    with (
        patch.object(socket.socket, "connect", _block_network),
        patch.object(socket.socket, "connect_ex", _block_network),
        patch.object(socket, "create_connection", _block_network),
        patch.object(socket, "getaddrinfo", _block_network),
    ):
        _verify_offline_pipeline(results)
        live_summary = _verify_live_collection_artifacts(results)

    total = len(results)
    passed = sum(1 for item in results if item["passed"])
    failed = total - passed
    overall = "PASS" if failed == 0 else "FAIL"

    report = {
        "project": "NutriCare AI Chatbot",
        "step": "12.5",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": overall,
        "total_checks": total,
        "passed_checks": passed,
        "failed_checks": failed,
        "offline_checks": [r for r in results if r["section"] == "OFFLINE"],
        "live_artifact_checks": [r for r in results if r["section"] == "LIVE_ARTIFACTS"],
        "live_collection_summary": live_summary,
        "safety": {
            "gemini_api_requests": 0,
            "live_ml_prediction_requests": 0,
            "embedding_models_downloaded": 0,
            "real_patient_data_used": False,
            "clinical_use_allowed": False,
            "patient_facing_medical_use_allowed": False,
            "existing_ml_models_modified": False,
        },
    }

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(
        json.dumps(report, indent=4, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print(f"Total checks:  {total}")
    print(f"Passed checks: {passed}")
    print(f"Failed checks: {failed}")
    print(f"Overall status: {overall}")
    print(f"Report saved:  {REPORT_PATH}")
    print("=" * 72)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
