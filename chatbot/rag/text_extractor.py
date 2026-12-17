"""
NutriCare AI - Safe Offline Plain Text and Markdown Extractor.

Extracts line-range structured blocks from permitted local `.txt` and `.md`
documents using strict UTF-8 validation, binary/control-character rejection,
heading/list/table/footnote preservation, and zero remote fetching or code execution.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

from chatbot.rag.content_structure import (
    ContentLimitError,
    RawExtractedElement,
    build_structured_blocks,
    contains_warning_cue,
    normalize_extracted_text,
)
from chatbot.rag.extraction_config import MAX_CONTENT_BLOCKS, MAX_EXTRACTED_CHARS, MAX_INPUT_FILE_BYTES
from chatbot.rag.extraction_schemas import StructuredContentBlock


_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_UL_RE = re.compile(r"^(\s*)([-*+])\s+(.+)$")
_OL_RE = re.compile(r"^(\s*)(\d+)[.)]\s+(.+)$")
_FOOTNOTE_RE = re.compile(r"^\[\^([^\]]+)\]:\s*(.+)$")
_TABLE_SEP_RE = re.compile(r"^\|?(?:\s*:?-{3,}:?\s*\|)+\s*$")

_BINARY_SIGNATURES = (b"MZ", b"\x7fELF", b"%PDF-", b"PK\x03\x04", b"\x1f\x8b\x08")


class TextExtractionError(RuntimeError):
    """Raised when text/Markdown decoding, binary checks, or bounds fail."""


@dataclass(frozen=True, slots=True)
class TextExtractionOutput:
    """Raw structured output returned by the plain text / Markdown extractor."""

    extracted_title: str | None
    content_blocks: tuple[StructuredContentBlock, ...]
    warnings: tuple[str, ...]
    line_count: int
    raw_size_bytes: int
    duration_seconds: float


def _has_disallowed_control_chars(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if code < 32 and ch not in ("\t", "\n", "\r"):
            return True
    return False


def _split_md_table_row(line: str) -> tuple[str, ...]:
    trimmed = line.strip()
    if trimmed.startswith("|"):
        trimmed = trimmed[1:]
    if trimmed.endswith("|"):
        trimmed = trimmed[:-1]
    return tuple(normalize_extracted_text(cell) for cell in trimmed.split("|"))


def extract_text_content(
    text: str,
    *,
    source_id: str,
    is_markdown: bool = False,
    fallback_title: str | None = None,
    raw_size_bytes: int | None = None,
    max_content_blocks: int = MAX_CONTENT_BLOCKS,
    max_extracted_chars: int = MAX_EXTRACTED_CHARS,
) -> TextExtractionOutput:
    """Parse UTF-8 plain text or Markdown into ordered line-referenced blocks."""
    start = time.monotonic()
    if not isinstance(text, str) or not text.strip():
        raise TextExtractionError("Text document is empty.")
    if "\x00" in text or _has_disallowed_control_chars(text):
        raise TextExtractionError("Unexpected null byte or control characters in text file.")

    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    elements: list[RawExtractedElement] = []
    warnings: list[str] = []
    extracted_title: str | None = None
    in_code_fence = False
    i = 0
    n = len(lines)

    while i < n:
        raw_line = lines[i]
        stripped = raw_line.strip()

        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            i += 1
            continue

        if in_code_fence:
            if stripped:
                # Code fence content stays literal prose, never interpreted or executed.
                elements.append(
                    RawExtractedElement(
                        kind="note",
                        text=normalize_extracted_text(raw_line),
                        source_location=f"lines:{i + 1}-{i + 1}",
                        severity_hint="code_literal",
                    )
                )
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        if is_markdown:
            m_head = _ATX_HEADING_RE.match(stripped)
            if m_head:
                level = len(m_head.group(1))
                htext = normalize_extracted_text(m_head.group(2))
                if htext:
                    if level == 1 and extracted_title is None:
                        extracted_title = htext
                    else:
                        elements.append(
                            RawExtractedElement(
                                kind="heading",
                                text=htext,
                                source_location=f"lines:{i + 1}-{i + 1}",
                                heading_level=level,
                                structural_metadata={"markdown": True},
                            )
                        )
                i += 1
                continue

            m_foot = _FOOTNOTE_RE.match(stripped)
            if m_foot:
                elements.append(
                    RawExtractedElement(
                        kind="footnote",
                        text=normalize_extracted_text(m_foot.group(2)),
                        source_location=f"lines:{i + 1}-{i + 1}",
                        citation_index=m_foot.group(1).strip(),
                    )
                )
                i += 1
                continue

            # GFM pipe table detection
            if (
                "|" in stripped
                and i + 1 < n
                and _TABLE_SEP_RE.match(lines[i + 1].strip())
            ):
                start_line = i + 1
                headers = _split_md_table_row(stripped)
                i += 2
                rows: list[tuple[str, ...]] = []
                while i < n and "|" in lines[i].strip() and lines[i].strip():
                    rows.append(_split_md_table_row(lines[i]))
                    i += 1
                rendered = "\n".join(
                    [" | ".join(headers), *(" | ".join(r) for r in rows)]
                )
                elements.append(
                    RawExtractedElement(
                        kind="table",
                        text=rendered,
                        source_location=f"lines:{start_line}-{i}",
                        headers=headers,
                        rows=tuple(rows),
                    )
                )
                continue

            # Blockquote
            if stripped.startswith(">"):
                start_line = i + 1
                quote_lines: list[str] = []
                while i < n and lines[i].strip().startswith(">"):
                    q = lines[i].strip().lstrip(">").strip()
                    if q:
                        quote_lines.append(q)
                    i += 1
                q_text = normalize_extracted_text(" ".join(quote_lines))
                if q_text:
                    kind = "warning" if contains_warning_cue(q_text) else "note"
                    elements.append(
                        RawExtractedElement(
                            kind=kind,
                            text=q_text,
                            source_location=f"lines:{start_line}-{i}",
                            severity_hint=kind,
                        )
                    )
                continue

        # Lists (ordered & unordered)
        m_ul = _UL_RE.match(raw_line)
        m_ol = _OL_RE.match(raw_line)
        if m_ul or m_ol:
            start_line = i + 1
            ordered = m_ol is not None
            items: list[str] = []
            depths: list[int] = []
            while i < n:
                cur = lines[i]
                mu = _UL_RE.match(cur)
                mo = _OL_RE.match(cur)
                if ordered and mo:
                    depths.append(len(mo.group(1)) // 2)
                    items.append(normalize_extracted_text(mo.group(3)))
                    i += 1
                elif not ordered and mu:
                    depths.append(len(mu.group(1)) // 2)
                    items.append(normalize_extracted_text(mu.group(3)))
                    i += 1
                else:
                    break
            if items:
                elements.append(
                    RawExtractedElement(
                        kind="ordered_list" if ordered else "unordered_list",
                        text="\n".join(items),
                        source_location=f"lines:{start_line}-{i}",
                        items=tuple(items),
                        nesting_depths=tuple(depths),
                    )
                )
            continue

        # Paragraph accumulation until blank line or structural delimiter
        start_line = i + 1
        para_lines: list[str] = []
        while i < n:
            cur_stripped = lines[i].strip()
            if not cur_stripped:
                break
            if is_markdown and (
                _ATX_HEADING_RE.match(cur_stripped)
                or cur_stripped.startswith(">")
                or _FOOTNOTE_RE.match(cur_stripped)
                or cur_stripped.startswith("```")
            ):
                break
            if _UL_RE.match(lines[i]) or _OL_RE.match(lines[i]):
                break
            para_lines.append(cur_stripped)
            i += 1

        para_text = normalize_extracted_text(" ".join(para_lines))
        if para_text:
            kind = (
                "warning"
                if contains_warning_cue(para_text)
                and ("warning" in para_text.lower() or "caution" in para_text.lower())
                else "paragraph"
            )
            elements.append(
                RawExtractedElement(
                    kind=kind,
                    text=para_text,
                    source_location=f"lines:{start_line}-{i}",
                    severity_hint="caution" if kind == "warning" else None,
                )
            )

    if extracted_title is None and fallback_title:
        extracted_title = normalize_extracted_text(fallback_title) or None

    if not elements:
        raise TextExtractionError("No readable text blocks found after parsing.")

    try:
        blocks = build_structured_blocks(
            source_id=source_id,
            document_title=extracted_title,
            elements=elements,
            title_source_location="lines:1-1",
            max_content_blocks=max_content_blocks,
            max_extracted_chars=max_extracted_chars,
        )
    except ContentLimitError as error:
        raise TextExtractionError(str(error)) from None

    effective_size = raw_size_bytes if raw_size_bytes is not None else len(text.encode("utf-8"))
    return TextExtractionOutput(
        extracted_title=extracted_title,
        content_blocks=blocks,
        warnings=tuple(warnings),
        line_count=n,
        raw_size_bytes=effective_size,
        duration_seconds=time.monotonic() - start,
    )


def extract_text_file(
    file_path: Path,
    *,
    source_id: str,
    is_markdown: bool | None = None,
    fallback_title: str | None = None,
    max_input_file_bytes: int = MAX_INPUT_FILE_BYTES,
    max_content_blocks: int = MAX_CONTENT_BLOCKS,
    max_extracted_chars: int = MAX_EXTRACTED_CHARS,
) -> TextExtractionOutput:
    """Safely open and extract structured content from a local `.txt` or `.md` file."""
    if not file_path.is_file():
        raise TextExtractionError(f"Text file does not exist: {file_path}")

    size = file_path.stat().st_size
    if size <= 0:
        raise TextExtractionError("Text file is empty.")
    if size > max_input_file_bytes:
        raise TextExtractionError(
            f"Text file size ({size} bytes) exceeds limit ({max_input_file_bytes} bytes)."
        )

    raw_bytes = file_path.read_bytes()
    if b"\x00" in raw_bytes or any(raw_bytes.lstrip().startswith(sig) for sig in _BINARY_SIGNATURES):
        raise TextExtractionError("Binary content detected inside text/Markdown file.")

    try:
        decoded = raw_bytes.decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as error:
        raise TextExtractionError(f"Invalid UTF-8 encoding in text file: {error}") from None

    md_mode = is_markdown if is_markdown is not None else file_path.suffix.lower() == ".md"
    return extract_text_content(
        decoded,
        source_id=source_id,
        is_markdown=md_mode,
        fallback_title=fallback_title,
        raw_size_bytes=size,
        max_content_blocks=max_content_blocks,
        max_extracted_chars=max_extracted_chars,
    )
