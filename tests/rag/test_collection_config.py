"""Automated tests for NutriCare AI medical document collection configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from chatbot.rag.collection_config import (
    BLOCKED_SOURCES_PATH,
    CANDIDATE_METADATA_DIR,
    CLINICAL_REVIEW_QUEUE_PATH,
    COLLECTION_MANIFEST_PATH,
    CONNECT_TIMEOUT_SECONDS,
    DISCOVERY_MANIFEST_PATH,
    MAX_DECOMPRESSED_BYTES,
    MAX_DOCUMENT_BYTES,
    MAX_DOCUMENT_DOWNLOADS,
    MAX_REDIRECTS,
    MAX_RETRIES,
    MAX_TOTAL_COLLECTION_BYTES,
    ORG_VERIFICATION_EVIDENCE_PATH,
    RAW_MEDICAL_DIR,
    REQUEST_TIMEOUT_SECONDS,
    TEMP_DOWNLOAD_DIR,
    CollectionConfig,
    CollectionConfigError,
    generate_safe_filename,
    resolve_raw_document_path,
)
from chatbot.rag.source_config import BASE_DIR, MEDICAL_KB_DIR, SOURCE_REGISTRY_DIR


def test_collection_directory_and_manifest_resolution():
    cfg = CollectionConfig()
    assert cfg.base_dir == BASE_DIR
    assert cfg.medical_kb_dir == MEDICAL_KB_DIR
    assert cfg.raw_dir == RAW_MEDICAL_DIR
    assert cfg.metadata_dir == CANDIDATE_METADATA_DIR
    assert cfg.temp_dir == TEMP_DOWNLOAD_DIR
    assert cfg.source_registry_dir == SOURCE_REGISTRY_DIR
    assert cfg.org_evidence_path == ORG_VERIFICATION_EVIDENCE_PATH
    assert cfg.discovery_manifest_path == DISCOVERY_MANIFEST_PATH
    assert cfg.collection_manifest_path == COLLECTION_MANIFEST_PATH
    assert cfg.clinical_review_queue_path == CLINICAL_REVIEW_QUEUE_PATH
    assert cfg.blocked_sources_path == BLOCKED_SOURCES_PATH


def test_safe_collection_limits_defaults():
    cfg = CollectionConfig()
    assert cfg.max_document_bytes == MAX_DOCUMENT_BYTES == 25 * 1024 * 1024
    assert cfg.max_decompressed_bytes == MAX_DECOMPRESSED_BYTES == 25 * 1024 * 1024
    assert cfg.max_total_collection_bytes == MAX_TOTAL_COLLECTION_BYTES == 250 * 1024 * 1024
    assert cfg.max_document_downloads == MAX_DOCUMENT_DOWNLOADS == 25
    assert cfg.max_redirects == MAX_REDIRECTS == 3
    assert cfg.max_retries == MAX_RETRIES == 2
    assert cfg.request_timeout_seconds == REQUEST_TIMEOUT_SECONDS == 60.0
    assert cfg.connect_timeout_seconds == CONNECT_TIMEOUT_SECONDS == 15.0
    assert cfg.sequential_only is True
    assert cfg.verify_tls is True
    assert cfg.trust_env is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"request_timeout_seconds": 0},
        {"request_timeout_seconds": -5},
        {"request_timeout_seconds": 121},
        {"request_timeout_seconds": True},
        {"connect_timeout_seconds": 0},
        {"connect_timeout_seconds": 61, "request_timeout_seconds": 60},
    ],
)
def test_invalid_timeout_rejected(kwargs):
    with pytest.raises(CollectionConfigError):
        CollectionConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_document_bytes": 500},
        {"max_document_bytes": 60 * 1024 * 1024},
        {"max_document_bytes": True},
        {"max_decompressed_bytes": 512},
        {"max_total_collection_bytes": 1024 * 1024, "max_document_bytes": 2 * 1024 * 1024},
        {"max_total_collection_bytes": 600 * 1024 * 1024},
        {"max_document_downloads": 0},
        {"max_document_downloads": 51},
        {"max_redirects": 6},
        {"max_retries": 4},
    ],
)
def test_invalid_size_and_count_limits_rejected(kwargs):
    with pytest.raises(CollectionConfigError):
        CollectionConfig(**kwargs)


@pytest.mark.parametrize(
    "field_name, bad_val",
    [
        ("sequential_only", False),
        ("verify_tls", False),
        ("trust_env", True),
        ("fail_closed", False),
        ("require_license_verification", False),
        ("require_clinical_review", False),
        ("require_human_reviewer", False),
        ("allow_automatic_approval", True),
        ("patient_facing_allowed", True),
        ("clinical_use_allowed", True),
    ],
)
def test_unsafe_configuration_rejected(field_name, bad_val):
    with pytest.raises(CollectionConfigError):
        CollectionConfig(**{field_name: bad_val})


def test_safe_filename_generation_and_path_containment(tmp_path):
    assert generate_safe_filename("who_diet_2026", "pdf") == "who_diet_2026.pdf"
    assert generate_safe_filename("nin_guide", "html") == "nin_guide.html"

    with pytest.raises(CollectionConfigError):
        generate_safe_filename("../evil", "pdf")
    with pytest.raises(CollectionConfigError):
        generate_safe_filename("who_doc", "exe")

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    resolved = resolve_raw_document_path("who_diet_2026.pdf", raw_dir=raw_dir)
    assert resolved == (raw_dir / "who_diet_2026.pdf").resolve()

    with pytest.raises(CollectionConfigError):
        resolve_raw_document_path("../escape.pdf", raw_dir=raw_dir)
