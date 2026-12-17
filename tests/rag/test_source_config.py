"""Automated tests for NutriCare AI medical source registry configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from chatbot.rag import source_config
from chatbot.rag.source_config import (
    APPROVED_ORGANIZATIONS_PATH,
    BASE_DIR,
    CLINICAL_USE_ALLOWED,
    DEFAULT_FAIL_CLOSED,
    DEFAULT_INGESTION_ALLOWED,
    DEFAULT_PATIENT_FACING_ALLOWED,
    FUTURE_QUERY_LANGUAGES,
    MAX_REGISTRY_FILE_BYTES,
    MEDICAL_KB_DIR,
    MEDICAL_SOURCE_POLICY_PATH,
    MEDICAL_SOURCE_REGISTRY_PATH,
    REGISTRY_SCHEMA_VERSION,
    SOURCE_REGISTRY_DIR,
    SUPPORTED_DOCUMENT_EXTENSIONS,
    SUPPORTED_DOCUMENT_FORMATS,
    SUPPORTED_LANGUAGES,
    SUPPORTED_MEDICAL_DOMAINS,
    SourceConfigError,
    SourceRegistryConfig,
    resolve_safe_path,
)


def test_directory_resolution():
    expected_base = Path(__file__).resolve().parent.parent.parent
    assert BASE_DIR == expected_base
    assert MEDICAL_KB_DIR == expected_base / "knowledge_base" / "medical"
    assert SOURCE_REGISTRY_DIR == MEDICAL_KB_DIR / "sources"
    assert MEDICAL_KB_DIR.is_dir()
    assert SOURCE_REGISTRY_DIR.is_dir()


def test_expected_registry_file_paths():
    assert APPROVED_ORGANIZATIONS_PATH == (
        SOURCE_REGISTRY_DIR / "approved_organizations.json"
    )
    assert MEDICAL_SOURCE_REGISTRY_PATH == (
        SOURCE_REGISTRY_DIR / "medical_source_registry.json"
    )
    assert MEDICAL_SOURCE_POLICY_PATH == (
        SOURCE_REGISTRY_DIR / "medical_source_policy.json"
    )


def test_supported_document_formats():
    assert SUPPORTED_DOCUMENT_FORMATS == ("pdf", "html", "txt", "md")
    for ext in (".pdf", ".html", ".htm", ".txt", ".md"):
        assert ext in SUPPORTED_DOCUMENT_EXTENSIONS


def test_supported_languages_excludes_tanglish():
    assert SUPPORTED_LANGUAGES == ("en", "ta")
    assert "tanglish" not in SUPPORTED_LANGUAGES
    assert "tanglish" in FUTURE_QUERY_LANGUAGES


def test_supported_medical_domains_count_and_entries():
    assert len(SUPPORTED_MEDICAL_DOMAINS) == 21
    expected = {
        "general_nutrition",
        "diabetes",
        "prediabetes",
        "hypertension",
        "masld",
        "obesity",
        "cardiovascular_disease",
        "dyslipidemia",
        "thyroid_disorders",
        "chronic_kidney_disease",
        "pcos",
        "anemia",
        "digestive_disorders",
        "food_allergies",
        "food_intolerances",
        "seasonal_nutrition",
        "hydration",
        "physical_activity",
        "general_medication_education",
        "emergency_guidance",
        "ncd_prevention",
    }
    assert set(SUPPORTED_MEDICAL_DOMAINS) == expected


def test_default_safety_configuration():
    cfg = SourceRegistryConfig()
    assert cfg.schema_version == REGISTRY_SCHEMA_VERSION
    assert DEFAULT_FAIL_CLOSED is True
    assert DEFAULT_INGESTION_ALLOWED is False
    assert DEFAULT_PATIENT_FACING_ALLOWED is False
    assert CLINICAL_USE_ALLOWED is False
    assert cfg.fail_closed is True
    assert cfg.default_ingestion_allowed is False
    assert cfg.patient_facing_allowed is False
    assert cfg.clinical_use_allowed is False
    assert cfg.max_registry_file_bytes == MAX_REGISTRY_FILE_BYTES


@pytest.mark.parametrize(
    "field_name, bad_value",
    [
        ("fail_closed", False),
        ("default_ingestion_allowed", True),
        ("patient_facing_allowed", True),
        ("clinical_use_allowed", True),
        ("require_organization_verification", False),
        ("require_source_authenticity", False),
        ("require_license_verification", False),
        ("require_usage_permission", False),
        ("require_file_integrity", False),
        ("require_clinical_review", False),
        ("require_human_reviewer", False),
    ],
)
def test_cannot_relax_mandatory_safety_config(field_name, bad_value):
    with pytest.raises(SourceConfigError):
        SourceRegistryConfig(**{field_name: bad_value})


@pytest.mark.parametrize("bad_size", [0, -1, 512, True, 100 * 1024 * 1024])
def test_file_size_restrictions(bad_size):
    with pytest.raises(SourceConfigError):
        SourceRegistryConfig(max_registry_file_bytes=bad_size)


@pytest.mark.parametrize("bad_days", [0, -5, True, 731])
def test_review_validity_bounds(bad_days):
    with pytest.raises(SourceConfigError):
        SourceRegistryConfig(review_validity_days=bad_days)


@pytest.mark.parametrize(
    "unsafe_path",
    [
        "",
        "   ",
        "raw/doc\x00.pdf",
        "../outside.pdf",
        "raw/../../secret.txt",
        "/etc/passwd",
        "C:\\Windows\\System32\\drivers\\etc\\hosts",
        "\\\\server\\share\\file.pdf",
    ],
)
def test_unsafe_path_rejection(tmp_path, unsafe_path):
    with pytest.raises(SourceConfigError):
        resolve_safe_path(unsafe_path, allowed_root=tmp_path)


def test_resolve_safe_path_valid_relative_and_escape_detection(tmp_path):
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    doc = raw_dir / "guide.pdf"
    doc.write_bytes(b"%PDF-1.4")

    resolved = resolve_safe_path("raw/guide.pdf", allowed_root=tmp_path)
    assert resolved == doc.resolve()

    outside = tmp_path.parent / "outside_escape.pdf"
    with pytest.raises(SourceConfigError):
        resolve_safe_path(
            outside,
            allowed_root=tmp_path,
            allow_absolute=True,
        )


def test_resolve_safe_path_blocks_symlink_or_junction(tmp_path, monkeypatch):
    sub = tmp_path / "raw"
    sub.mkdir()
    target = sub / "doc.pdf"
    target.write_bytes(b"%PDF-1.4")

    monkeypatch.setattr(
        source_config,
        "_is_junction_or_symlink",
        lambda path: path.name == "doc.pdf",
    )
    with pytest.raises(SourceConfigError, match="Symlink or directory junction"):
        resolve_safe_path("raw/doc.pdf", allowed_root=tmp_path)
