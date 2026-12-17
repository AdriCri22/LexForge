"""Métricas de OCR: CER, WER y tasa de error de acentos."""

from __future__ import annotations

import pytest

from ocr.internal.metrics import aggregate, score_lines, score_text


def test_identical_text_has_zero_errors():
    # ARRANGE
    reference, hypothesis = 'sense potència i, amb o sense', 'sense potència i, amb o sense'

    # ACT
    result = score_text(reference, hypothesis)

    # ASSERT
    assert (result.cer, result.wer, result.accent_error_rate) == (0.0, 0.0, 0.0)
    assert result.accent_total == 1


def test_missing_accent_counts_as_accent_only_error():
    # ARRANGE
    reference, hypothesis = 'potència', 'potencia'

    # ACT
    result = score_text(reference, hypothesis)

    # ASSERT
    assert result.char_errors == 1
    assert result.word_errors == 1
    assert result.accent_errors == 1
    assert result.accent_only_errors == 1
    assert result.accent_error_rate == 1.0


def test_wrong_letter_in_accented_position_is_not_accent_only():
    # ARRANGE
    reference, hypothesis = 'potència', 'potxncia'

    # ACT
    result = score_text(reference, hypothesis)

    # ASSERT
    assert result.accent_errors == 1
    assert result.accent_only_errors == 0


def test_middle_dot_is_an_accent_character():
    # ARRANGE
    reference, hypothesis = 'sol·licitar', 'sol.licitar'

    # ACT
    result = score_text(reference, hypothesis)

    # ASSERT
    assert result.accent_total == 1
    assert result.accent_errors == 1


def test_invented_accent_is_reported_as_spurious():
    # ARRANGE
    reference, hypothesis = 'licencia', 'licència'

    # ACT
    result = score_text(reference, hypothesis)

    # ASSERT
    assert result.accent_total == 0
    assert result.spurious_accents == 1
    assert result.accent_error_rate == 0.0


def test_hyphenated_line_break_is_rejoined_before_comparing():
    # ARRANGE
    reference = ["l'ajuntament és un ens"]
    hypothesis = ["l'ajunta-", "ment és un ens"]

    # ACT
    result = score_lines(reference, hypothesis)

    # ASSERT
    assert result.cer == 0.0


def test_typographic_dashes_and_dot_leaders_are_equivalent():
    # ARRANGE
    reference, hypothesis = 'Betum ........ 5 — total', 'Betum 5 - total'

    # ACT
    result = score_text(reference, hypothesis)

    # ASSERT
    assert result.cer == 0.0


def test_word_errors_are_split_into_omissions_additions_and_substitutions():
    # ARRANGE
    reference, hypothesis = "un dos tres cuatro", "un dos X cuatro cinco"

    # ACT
    result = score_text(reference, hypothesis)

    # ASSERT
    assert result.word_substitutions == 1
    assert result.word_additions == 1
    assert result.word_omissions == 0


def test_a_missing_word_is_an_omission():
    # ARRANGE
    reference, hypothesis = "de les sancions", "les sancions"

    # ACT
    result = score_text(reference, hypothesis)

    # ASSERT
    assert result.word_omissions == 1
    assert result.word_additions == 0
    assert result.word_substitutions == 0


def test_a_punctuation_change_is_counted_as_punctuation_error():
    # ARRANGE
    reference, hypothesis = "a, b", "a; b"

    # ACT
    result = score_text(reference, hypothesis)

    # ASSERT
    assert result.punctuation_errors == 1
    assert result.hyphen_errors == 0


def test_a_hyphen_change_is_counted_as_hyphen_error():
    # ARRANGE
    reference, hypothesis = "per a", "per-a"

    # ACT
    result = score_text(reference, hypothesis)

    # ASSERT
    assert result.hyphen_errors == 1
    assert result.punctuation_errors == 0


def test_aggregate_weights_by_reference_size():
    # ARRANGE
    short = score_text("ab", "ax")
    long = score_text("abcdefghij", "abcdefghij")

    # ACT
    total = aggregate([short, long])

    # ASSERT
    assert total.cer == pytest.approx(1 / 12)
    assert total.word_substitutions == 1
    assert total.punctuation_errors == 0
