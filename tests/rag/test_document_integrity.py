"""Automated tests for NutriCare AI medical document integrity verifier."""

from __future__ import annotations

import hashlib
from pathlib import Path

from chatbot.rag.document_integrity import verify_document_integrity


def _write_raw(tmp_path: Path, name: str, data: bytes) -> tuple[Path, str, str]:
    kb = tmp_path / "medical"
    raw = kb / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    target = raw / name
    target.write_bytes(data)
    return kb, f"raw/{name}", hashlib.sha256(data).hexdigest()


def test_valid_pdf_and_synthetic_html_pass(tmp_path):
    pdf_bytes = b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF\n"
    kb, rel_pdf, pdf_sha = _write_raw(tmp_path, "who_guide_01.pdf", pdf_bytes)
    res_pdf = verify_document_integrity(
        source_id="who_guide_01",
        local_file_path=rel_pdf,
        document_format="pdf",
        expected_sha256=pdf_sha,
        content_type="application/pdf",
        allowed_root=kb,
    )
    assert res_pdf.passed is True
    assert res_pdf.signature_ok is True
    assert res_pdf.sha256_ok is True
    assert len(res_pdf.limitations) >= 1

    html_bytes = b"<!DOCTYPE html><html><body><h1>Nutrition</h1><p>Guide</p></body></html>"
    kb, rel_html, html_sha = _write_raw(tmp_path, "cdc_guide_01.html", html_bytes)
    res_html = verify_document_integrity(
        source_id="cdc_guide_01",
        local_file_path=rel_html,
        document_format="html",
        expected_sha256=html_sha,
        content_type="text/html",
        allowed_root=kb,
    )
    assert res_html.passed is True
    assert res_html.signature_ok is True


def test_invalid_signature_empty_corrupted_and_sha_mismatch(tmp_path):
    kb, rel_bad, sha_bad = _write_raw(tmp_path, "bad_sig.pdf", b"NOT A PDF FILE")
    res_sig = verify_document_integrity(
        source_id="bad_sig",
        local_file_path=rel_bad,
        document_format="pdf",
        expected_sha256=sha_bad,
        allowed_root=kb,
    )
    assert res_sig.passed is False
    assert res_sig.signature_ok is False

    kb, rel_empty, _ = _write_raw(tmp_path, "empty_doc.pdf", b"")
    res_empty = verify_document_integrity(
        source_id="empty_doc",
        local_file_path=rel_empty,
        document_format="pdf",
        allowed_root=kb,
    )
    assert res_empty.passed is False
    assert res_empty.non_empty_ok is False

    kb, rel_corrupt, sha_corrupt = _write_raw(
        tmp_path,
        "truncated_doc.pdf",
        b"%PDF-1.4\n1 0 obj\n<<>>",
    )
    res_corrupt = verify_document_integrity(
        source_id="truncated_doc",
        local_file_path=rel_corrupt,
        document_format="pdf",
        expected_sha256=sha_corrupt,
        allowed_root=kb,
    )
    assert res_corrupt.passed is False

    valid_pdf = b"%PDF-1.4\n%%EOF\n"
    kb, rel_ok, _ = _write_raw(tmp_path, "sha_mismatch.pdf", valid_pdf)
    res_sha = verify_document_integrity(
        source_id="sha_mismatch",
        local_file_path=rel_ok,
        document_format="pdf",
        expected_sha256="0" * 64,
        allowed_root=kb,
    )
    assert res_sha.passed is False
    assert res_sha.sha256_ok is False


def test_executable_html_masquerade_duplicate_hash_and_unsafe_path(tmp_path):
    # Executable PE header disguised as .pdf
    kb, rel_exe, _ = _write_raw(tmp_path, "fake_exe.pdf", b"MZ\x90\x00%PDF-1.4%%EOF")
    res_exe = verify_document_integrity(
        source_id="fake_exe",
        local_file_path=rel_exe,
        document_format="pdf",
        allowed_root=kb,
    )
    assert res_exe.passed is False
    assert res_exe.no_executable_or_archive_ok is False

    # HTML page masquerading as .pdf
    kb, rel_masq, _ = _write_raw(
        tmp_path,
        "html_masq.pdf",
        b"<!DOCTYPE html><html><body>Error page</body></html>",
    )
    res_masq = verify_document_integrity(
        source_id="html_masq",
        local_file_path=rel_masq,
        document_format="pdf",
        allowed_root=kb,
    )
    assert res_masq.passed is False
    assert res_masq.no_html_masquerade_ok is False

    # Duplicate hash detection
    valid_pdf = b"%PDF-1.4\n%%EOF\n"
    kb, rel_dup, dup_sha = _write_raw(tmp_path, "dup_doc.pdf", valid_pdf)
    res_dup = verify_document_integrity(
        source_id="dup_doc",
        local_file_path=rel_dup,
        document_format="pdf",
        expected_sha256=dup_sha,
        seen_hashes=(dup_sha,),
        allowed_root=kb,
    )
    assert res_dup.passed is False

    # Unsafe path rejection
    res_path = verify_document_integrity(
        source_id="bad_path",
        local_file_path="../outside.pdf",
        document_format="pdf",
        allowed_root=kb,
    )
    assert res_path.passed is False
    assert res_path.safe_path_ok is False
