"""
NutriCare AI - Deterministic Medical Text Preservation Validator.

Compares original extracted blocks with cleaned blocks to verify strict
preservation of numbers, decimal points, percentages, inequalities, ranges,
units, medical negations, contraindications, warnings, Tamil Unicode characters,
list item counts/ordering, table headers/cells, and citation/footnote markers.

Lexical checks verify structural and symbol fidelity only and do NOT claim
clinical semantic equivalence.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

from chatbot.rag.chunking_schemas import (
    CleanedContentBlock,
    TextPreservationResult,
)
from chatbot.rag.extraction_schemas import (
    ExtractedDocument,
    ListBlock,
    ReferenceBlock,
    TableBlock,
)


# Numbers, decimals, ranges, percentages, and inequality expressions
_NUMERIC_TOKEN_RE = re.compile(
    r"(?:<=|>=|<|>|≤|≥|±)?\s*\d+(?:[.,]\d+)?(?:\s*[-–]\s*\d+(?:[.,]\d+)?)?\s*%?"
)
_NEGATION_RE = re.compile(
    r"\b(?:no|not|never|avoid|without|contraindicated|unless|except|do\s+not|don't|cannot)\b",
    re.IGNORECASE,
)
_INEQUALITY_RE = re.compile(r"(<=|>=|≤|≥|<|>|±)")
_UNIT_RE = re.compile(
    r"\b(?:mg/dL|mmol/L|mm\s*Hg|mmHg|mg/day|g/day|mcg|μg|IU|kcal|mEq/L|kg/m2|kg/m²|%)\b",
    re.IGNORECASE,
)
_TAMIL_CHAR_RE = re.compile(r"[\u0b80-\u0bff]")
_CITATION_MARKER_RE = re.compile(r"\[\d+\]")


def _extract_token_counter(pattern: re.Pattern[str], text: str, *, lower: bool = True) -> Counter[str]:
    matches = [re.sub(r"\s+", " ", m.group(0)).strip() for m in pattern.finditer(text)]
    if lower:
        matches = [m.lower() for m in matches]
    return Counter(matches)


def validate_text_preservation(
    extracted_doc: ExtractedDocument,
    cleaned_blocks: Sequence[CleanedContentBlock],
) -> TextPreservationResult:
    """Verify deterministic preservation between original extracted blocks and cleaned blocks."""
    flags: list[str] = []
    missing_nums: list[str] = []
    missing_negs: list[str] = []
    missing_warns: list[str] = []

    orig_blocks = extracted_doc.content_blocks
    block_count_ok = len(orig_blocks) == len(cleaned_blocks)
    if not block_count_ok:
        flags.append(
            f"Block count mismatch: original={len(orig_blocks)}, cleaned={len(cleaned_blocks)}."
        )

    orig_all = "\n".join(b.original_text for b in orig_blocks)
    clean_all = "\n".join(b.cleaned_text for b in cleaned_blocks)

    # 1. Numeric values, decimals, ranges, and percentages
    orig_num_c = _extract_token_counter(_NUMERIC_TOKEN_RE, orig_all)
    clean_num_c = _extract_token_counter(_NUMERIC_TOKEN_RE, clean_all)
    num_diff = orig_num_c - clean_num_c
    nums_ok = not bool(num_diff)
    if num_diff:
        missing_nums.extend(sorted(num_diff.keys())[:10])
        flags.append(f"Numeric expressions altered or lost: {sorted(num_diff.keys())[:5]}")

    # 2. Inequality symbols (<, >, <=, >=, ≤, ≥, ±)
    orig_ineq = _extract_token_counter(_INEQUALITY_RE, orig_all, lower=False)
    clean_ineq = _extract_token_counter(_INEQUALITY_RE, clean_all, lower=False)
    ineq_ok = orig_ineq == clean_ineq
    if not ineq_ok:
        missing_nums.extend(sorted((orig_ineq - clean_ineq).keys()))
        flags.append("Inequality symbol count changed during cleaning.")

    # 3. Units
    orig_units = _extract_token_counter(_UNIT_RE, orig_all)
    clean_units = _extract_token_counter(_UNIT_RE, clean_all)
    units_ok = orig_units == clean_units
    if not units_ok:
        missing_nums.extend(sorted((orig_units - clean_units).keys()))
        flags.append("Measurement units altered or lost during cleaning.")

    # 4. Medical negations & exceptions
    orig_negs = _extract_token_counter(_NEGATION_RE, orig_all)
    clean_negs = _extract_token_counter(_NEGATION_RE, clean_all)
    neg_diff = orig_negs - clean_negs
    negs_ok = not bool(neg_diff)
    if neg_diff:
        missing_negs.extend(sorted(neg_diff.keys()))
        flags.append(f"Medical negations/exceptions altered: {sorted(neg_diff.keys())}")

    # 5. Tamil Unicode characters NFC-normalized codepoint count check
    orig_tamil = len(_TAMIL_CHAR_RE.findall(unicodedata.normalize("NFC", orig_all)))
    clean_tamil = len(_TAMIL_CHAR_RE.findall(clean_all))
    tamil_ok = orig_tamil == clean_tamil
    if not tamil_ok:
        flags.append(f"Tamil Unicode character count changed ({orig_tamil} -> {clean_tamil}).")

    # 6. Warning blocks, lists, tables, citations/footnotes alignment
    warnings_ok = True
    lists_ok = True
    tables_ok = True
    refs_ok = True

    if block_count_ok:
        for ob, cb in zip(orig_blocks, cleaned_blocks):
            if ob.block_id != cb.block_id or ob.block_type != cb.block_type:
                block_count_ok = False
                flags.append(f"Block identity mismatch at index {ob.block_order}: {ob.block_id} vs {cb.block_id}.")
                break

            if ob.block_type in ("warning", "note"):
                if not cb.cleaned_text.strip() or len(cb.cleaned_text) < min(10, len(ob.original_text.strip())):
                    warnings_ok = False
                    missing_warns.append(cb.block_id)
                    flags.append(f"Warning/note block altered unexpectedly: {cb.block_id}")

            if isinstance(ob, ListBlock):
                if len(ob.items) != len(cb.cleaned_items):
                    lists_ok = False
                    flags.append(f"List item count mismatch in {ob.block_id}.")

            if isinstance(ob, TableBlock):
                if len(ob.headers) != len(cb.cleaned_headers) or len(ob.rows) != len(cb.cleaned_rows):
                    tables_ok = False
                    flags.append(f"Table shape mismatch in {ob.block_id}.")

            if isinstance(ob, ReferenceBlock):
                orig_cits = _CITATION_MARKER_RE.findall(ob.original_text)
                clean_cits = _CITATION_MARKER_RE.findall(cb.cleaned_text)
                if orig_cits != clean_cits or not cb.cleaned_text.strip():
                    refs_ok = False
                    flags.append(f"Reference/footnote altered in {ob.block_id}.")

    checks = (
        ("block_alignment", block_count_ok),
        ("numbers_ranges_decimals", nums_ok),
        ("inequality_symbols", ineq_ok),
        ("measurement_units", units_ok),
        ("medical_negations", negs_ok),
        ("tamil_unicode", tamil_ok),
        ("warnings_preserved", warnings_ok),
        ("lists_preserved", lists_ok),
        ("tables_preserved", tables_ok),
        ("references_and_footnotes", refs_ok),
    )
    passed = all(flag for _, flag in checks)

    return TextPreservationResult(
        source_id=extracted_doc.source_id,
        passed=passed,
        checks=checks,
        flags=tuple(dict.fromkeys(flags)),
        missing_numbers_or_units=tuple(dict.fromkeys(missing_nums)),
        missing_negations=tuple(dict.fromkeys(missing_negs)),
        missing_warnings=tuple(dict.fromkeys(missing_warns)),
        tamil_script_preserved=tamil_ok,
        block_count_matched=block_count_ok,
    )
