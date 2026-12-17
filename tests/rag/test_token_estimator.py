import pytest

from chatbot.rag.token_estimator import (
    TokenEstimationError,
    estimate_chunk_tokens,
    estimate_tokens,
)


def test_token_estimation_for_english_tamil_tanglish_and_numbers() -> None:
    eng = estimate_tokens("Maintain systolic blood pressure < 120 mm Hg and HbA1c <= 7.0%.")
    assert eng.is_exact_model_tokenizer is False
    assert eng.unicode_script_detected == "latin_ascii"
    # Conservative subword + operator estimation must be higher than raw whitespace words (11 words)
    assert eng.estimated_token_count > eng.word_count
    assert "STEP 12.8" in eng.calibration_note

    tamil = estimate_tokens("நீரிழிவு நோயாளிகள் சர்க்கரை மற்றும் உப்பு அளவை கட்டுப்படுத்த வேண்டும்.")
    assert tamil.is_exact_model_tokenizer is False
    assert tamil.unicode_script_detected == "tamil"
    assert tamil.estimated_token_count > tamil.word_count

    tanglish = estimate_tokens("Daily morning idli 2 + sambar; sugar check <= 140 mg/dL, தினமும் நடைப்பயிற்சி.")
    assert tanglish.is_exact_model_tokenizer is False
    assert tanglish.unicode_script_detected == "mixed_tamil_latin"
    assert tanglish.numeric_symbol_count >= 3


def test_empty_deterministic_heading_context_and_invalid_input() -> None:
    empty = estimate_tokens("   ")
    assert empty.estimated_token_count == 0
    assert empty.is_exact_model_tokenizer is False

    r1 = estimate_chunk_tokens(("Healthy Diet", "Fats"), "Limit trans fats to < 1% of energy.")
    r2 = estimate_chunk_tokens(("Healthy Diet", "Fats"), "Limit trans fats to < 1% of energy.")
    assert r1 == r2
    body_only = estimate_tokens("Limit trans fats to < 1% of energy.")
    assert r1.estimated_token_count > body_only.estimated_token_count

    with pytest.raises(TokenEstimationError):
        estimate_tokens(12345)  # type: ignore[arg-type]
