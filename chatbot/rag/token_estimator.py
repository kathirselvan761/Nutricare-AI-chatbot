"""
NutriCare AI - Offline Conservative Token Estimator.

Provides deterministic offline token count estimation supporting English prose,
medical abbreviations, numerical/unit expressions, punctuation, Tamil Unicode,
Tanglish mixed script, and heading context prefixes without downloading any
model or tokenizer.

Outputs are strictly labeled as estimated tokens and never claimed as exact
embedding model tokenizer counts (which require verification in STEP 12.8).
"""

from __future__ import annotations

import math
import re

from chatbot.rag.chunking_config import TOKEN_ESTIMATOR_VERSION
from chatbot.rag.chunking_schemas import TokenEstimationResult


_TOKEN_UNIT_RE = re.compile(
    r"[A-Za-z]+|\d+(?:[.,]\d+)?|[\u0b80-\u0bff]+|[^\sA-Za-z0-9\u0b80-\u0bff]",
)
_ASCII_WORD_RE = re.compile(r"^[A-Za-z]+$")
_TAMIL_SEQ_RE = re.compile(r"^[\u0b80-\u0bff]+$")
_NUM_OR_SYMBOL_RE = re.compile(r"(?:\d|[^\sA-Za-z0-9])")


class TokenEstimationError(ValueError):
    """Raised on invalid input types passed to the offline token estimator."""


def format_heading_context_prefix(heading_path: tuple[str, ...]) -> str:
    """Format canonical heading context prefix included in chunk text and token budget."""
    clean_parts = [part.strip() for part in heading_path if isinstance(part, str) and part.strip()]
    if not clean_parts:
        return ""
    return f"[{' > '.join(clean_parts)}]"


def estimate_tokens(
    text: str,
    *,
    estimator_version: str = TOKEN_ESTIMATOR_VERSION,
) -> TokenEstimationResult:
    """
    Estimate subword token count conservatively offline without a model tokenizer.

    Never equates whitespace-separated words with tokens: splits long medical
    words (~4 chars/subword), punctuation/numeric operators, and applies a
    1.35x Tamil Unicode subword overhead factor.
    """
    if not isinstance(text, str):
        raise TokenEstimationError("text must be a string for token estimation.")

    stripped = text.strip()
    if not stripped:
        return TokenEstimationResult(
            text_char_count=0,
            word_count=0,
            non_ascii_char_count=0,
            unicode_script_detected="none",
            numeric_symbol_count=0,
            estimated_token_count=0,
            estimation_method="conservative_unicode_subword_heuristic",
            estimator_version=estimator_version,
            is_exact_model_tokenizer=False,
            calibration_note=(
                "Provisional offline estimate only; exact embedding model tokenizer "
                "verification is required in STEP 12.8."
            ),
        )

    words = stripped.split()
    non_ascii_chars = sum(1 for ch in stripped if ord(ch) > 127)
    has_tamil = any("\u0b80" <= ch <= "\u0bff" for ch in stripped)
    has_ascii = any(("a" <= ch <= "z") or ("A" <= ch <= "Z") for ch in stripped)

    if has_tamil and has_ascii:
        script_label = "mixed_tamil_latin"
    elif has_tamil:
        script_label = "tamil"
    elif non_ascii_chars > 0:
        script_label = "mixed_unicode_latin"
    else:
        script_label = "latin_ascii"

    est = 0
    num_sym_count = 0
    for match in _TOKEN_UNIT_RE.finditer(stripped):
        tok = match.group(0)
        if _ASCII_WORD_RE.fullmatch(tok):
            est += 1 if len(tok) <= 6 else math.ceil(len(tok) / 4.2)
        elif _TAMIL_SEQ_RE.fullmatch(tok):
            # Conservative SentencePiece subword factor for agglutinative Tamil tokens
            est += max(1, math.ceil(len(tok) * 1.35))
        elif tok.isdigit() or any(ch.isdigit() for ch in tok):
            num_sym_count += 1
            est += max(1, math.ceil(len(tok) / 3.0))
        else:
            num_sym_count += 1
            est += max(1, math.ceil(len(tok) * 1.25)) if any(ord(c) > 127 for c in tok) else 1

    return TokenEstimationResult(
        text_char_count=len(stripped),
        word_count=len(words),
        non_ascii_char_count=non_ascii_chars,
        unicode_script_detected=script_label,
        numeric_symbol_count=num_sym_count,
        estimated_token_count=max(1, est),
        estimation_method="conservative_unicode_subword_heuristic",
        estimator_version=estimator_version,
        is_exact_model_tokenizer=False,
        calibration_note=(
            "Provisional offline estimate only (NOT exact model tokens); exact embedding "
            "model tokenizer verification is required in STEP 12.8."
        ),
    )


def estimate_chunk_tokens(
    heading_path: tuple[str, ...],
    body_text: str,
    *,
    estimator_version: str = TOKEN_ESTIMATOR_VERSION,
) -> TokenEstimationResult:
    """Estimate tokens over canonical `[heading_path]\\n<body>` chunk representation."""
    prefix = format_heading_context_prefix(heading_path)
    full = f"{prefix}\n{body_text.strip()}".strip() if prefix else body_text.strip()
    return estimate_tokens(full, estimator_version=estimator_version)
