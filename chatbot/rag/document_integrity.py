"""
NutriCare AI - Medical Document Integrity Verifier.

Offline verification of downloaded or local candidate documents without
extracting full document text or executing embedded scripts/actions.
"""

from __future__ import annotations

import hmac
from collections.abc import Iterable
from pathlib import Path

from chatbot.rag.collection_config import (
    ALLOWED_CONTENT_TYPES,
    MAX_DOCUMENT_BYTES,
    validate_safe_filename,
)
from chatbot.rag.collection_schemas import DocumentIntegrityResult
from chatbot.rag.source_config import (
    MEDICAL_KB_DIR,
    SUPPORTED_DOCUMENT_EXTENSIONS,
    SourceConfigError,
    resolve_safe_path,
)
from chatbot.rag.source_validator import (
    SourceValidationError,
    compute_file_sha256,
    validate_sha256_format,
)


_FORBIDDEN_MAGIC_PREFIXES = (
    (b"MZ", "Windows PE executable header detected"),
    (b"\x7fELF", "ELF executable header detected"),
    (b"\xfe\xed\xfa\xce", "Mach-O executable header detected"),
    (b"\xfe\xed\xfa\xcf", "Mach-O 64-bit executable header detected"),
    (b"\xca\xfe\xba\xbe", "Mach-O universal binary header detected"),
    (b"PK\x03\x04", "ZIP/DOCX/JAR archive header detected"),
    (b"PK\x05\x06", "Empty ZIP archive header detected"),
    (b"Rar!", "RAR archive header detected"),
    (b"7z\xbc\xaf\x27\x1c", "7z archive header detected"),
    (b"\x1f\x8b\x08", "GZIP archive header detected"),
    (b"#!", "Executable script shebang detected"),
)

_HTML_MARKERS = (
    b"<!doctype html",
    b"<html",
    b"<head",
    b"<body",
    b"<title",
    b"<main",
    b"<article",
    b"<p",
    b"<h1",
)

INTEGRITY_LIMITATION = (
    "A valid file signature and SHA256 confirm structural integrity and digest "
    "consistency only; they do not prove the file is malware-free or medically accurate."
)


def verify_document_integrity(
    *,
    source_id: str,
    local_file_path: str,
    document_format: str,
    expected_sha256: str | None = None,
    content_type: str | None = None,
    allowed_root: Path = MEDICAL_KB_DIR,
    max_document_bytes: int = MAX_DOCUMENT_BYTES,
    seen_hashes: Iterable[str] = (),
    seen_source_ids: Iterable[str] = (),
) -> DocumentIntegrityResult:
    """Verify containment, filename, extension, signature, SHA256, and duplicates."""
    reasons: list[str] = []

    if source_id in set(seen_source_ids):
        reasons.append(f"Duplicate source_id detected: {source_id}")

    safe_path_ok = True
    resolved: Path | None = None
    try:
        resolved = resolve_safe_path(
            local_file_path,
            allowed_root=allowed_root,
            allow_absolute=False,
        )
    except SourceConfigError as error:
        safe_path_ok = False
        reasons.append(str(error))

    safe_filename_ok = True
    if resolved is not None:
        try:
            validate_safe_filename(resolved.name)
        except Exception as error:
            safe_filename_ok = False
            reasons.append(str(error))
    else:
        safe_filename_ok = False

    extension_ok = False
    if resolved is not None:
        suffix = resolved.suffix.lower()
        extension_ok = suffix in SUPPORTED_DOCUMENT_EXTENSIONS
        if not extension_ok:
            reasons.append(f"Unsupported file extension: {suffix or '<none>'}")
        elif document_format == "pdf" and suffix != ".pdf":
            extension_ok = False
            reasons.append("Expected .pdf extension for pdf format.")
        elif document_format == "html" and suffix not in (".html", ".htm"):
            extension_ok = False
            reasons.append("Expected .html/.htm extension for html format.")
        elif document_format == "txt" and suffix != ".txt":
            extension_ok = False
            reasons.append("Expected .txt extension for txt format.")
        elif document_format == "md" and suffix != ".md":
            extension_ok = False
            reasons.append("Expected .md extension for md format.")

    file_exists = bool(resolved is not None and resolved.is_file())
    if not file_exists:
        reasons.append(f"File does not exist on disk: {local_file_path}")

    file_size = 0
    non_empty_ok = False
    size_within_limit_ok = False
    mime_consistent_ok = True
    signature_ok = False
    no_exec_or_archive_ok = True
    no_html_masquerade_ok = True
    sha256_ok = False
    computed_sha256: str | None = None

    if content_type is not None and document_format in ALLOWED_CONTENT_TYPES:
        base_mime = content_type.split(";", 1)[0].strip().lower()
        if base_mime not in ALLOWED_CONTENT_TYPES[document_format]:
            mime_consistent_ok = False
            reasons.append(
                f"MIME type '{base_mime}' inconsistent with '{document_format}'."
            )

    if file_exists and resolved is not None:
        file_size = resolved.stat().st_size
        non_empty_ok = file_size > 0
        if not non_empty_ok:
            reasons.append("Document file is empty (0 bytes).")

        size_within_limit_ok = file_size <= max_document_bytes
        if not size_within_limit_ok:
            reasons.append(
                f"Document size ({file_size} bytes) exceeds limit ({max_document_bytes} bytes)."
            )

        if non_empty_ok:
            with resolved.open("rb") as handle:
                head = handle.read(4096)
                tail = b""
                if file_size > 2048:
                    handle.seek(max(0, file_size - 2048))
                    tail = handle.read(2048)
                else:
                    tail = head

            stripped_head = head.lstrip()
            for magic, message in _FORBIDDEN_MAGIC_PREFIXES:
                if stripped_head.startswith(magic) or head.startswith(magic):
                    no_exec_or_archive_ok = False
                    reasons.append(message)

            if document_format == "pdf":
                lowered_head = stripped_head[:512].lower()
                if any(lowered_head.startswith(m) for m in _HTML_MARKERS):
                    no_html_masquerade_ok = False
                    reasons.append("Suspicious HTML content masquerading as a PDF file.")
                if b"%PDF-1." in head[:1024] or b"%PDF-2." in head[:1024]:
                    if b"%%EOF" in tail or b"%%EOF" in head:
                        signature_ok = True
                    else:
                        reasons.append("Corrupted PDF: missing %%EOF trailer marker.")
                else:
                    reasons.append("Invalid PDF header signature.")

            elif document_format in ("html", "txt", "md"):
                if b"\x00" in head:
                    no_exec_or_archive_ok = False
                    reasons.append("Unexpected binary null bytes in text/HTML file.")
                else:
                    try:
                        # Check head UTF-8 decodability without full text extraction.
                        head[:2048].decode("utf-8", errors="strict")
                        text_valid = True
                    except UnicodeDecodeError:
                        try:
                            # Allow multi-byte boundary at end of 2048 slice.
                            head[:2044].decode("utf-8", errors="strict")
                            text_valid = True
                        except UnicodeDecodeError:
                            text_valid = False

                    if not text_valid:
                        reasons.append("Invalid UTF-8 encoding in text/HTML document.")
                    elif document_format == "html":
                        lower_chunk = head.lower()
                        if any(marker in lower_chunk for marker in _HTML_MARKERS):
                            signature_ok = True
                        else:
                            reasons.append("HTML document is missing recognizable HTML tags.")
                    else:
                        if stripped_head.startswith(b"%PDF-"):
                            reasons.append("PDF bytes found in text/markdown document.")
                        else:
                            signature_ok = True

        computed_sha256 = compute_file_sha256(resolved)
        if computed_sha256 in {h.lower() for h in seen_hashes}:
            reasons.append("Duplicate file SHA256 detected.")
        elif expected_sha256 is not None:
            try:
                expected_norm = validate_sha256_format(expected_sha256)
                if hmac.compare_digest(computed_sha256, expected_norm):
                    sha256_ok = True
                else:
                    reasons.append("SHA256 digest mismatch.")
            except SourceValidationError as error:
                reasons.append(str(error))
        else:
            sha256_ok = True

    passed = (
        safe_path_ok
        and safe_filename_ok
        and extension_ok
        and file_exists
        and non_empty_ok
        and size_within_limit_ok
        and mime_consistent_ok
        and signature_ok
        and sha256_ok
        and no_exec_or_archive_ok
        and no_html_masquerade_ok
        and not any("Duplicate" in r for r in reasons)
    )

    return DocumentIntegrityResult(
        source_id=source_id,
        passed=passed,
        file_exists=file_exists,
        safe_path_ok=safe_path_ok,
        safe_filename_ok=safe_filename_ok,
        extension_ok=extension_ok,
        non_empty_ok=non_empty_ok,
        size_within_limit_ok=size_within_limit_ok,
        mime_consistent_ok=mime_consistent_ok,
        signature_ok=signature_ok,
        sha256_ok=sha256_ok,
        no_executable_or_archive_ok=no_exec_or_archive_ok,
        no_html_masquerade_ok=no_html_masquerade_ok,
        file_size_bytes=file_size,
        computed_sha256=computed_sha256,
        reasons=tuple(dict.fromkeys(reasons)),
        limitations=(INTEGRITY_LIMITATION,),
    )
