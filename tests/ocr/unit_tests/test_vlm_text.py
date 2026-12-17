"""Texto de una parte leído por Surya OCR 2.5: limpieza, párrafos y bucles."""
from __future__ import annotations

from ocr.internal.vlm_text import clean, is_loop, paragraphs, region_text


def test_clean_removes_table_html_and_entities_but_keeps_markdown_marks():
    # ARRANGE
    text = "## CAPÍTOL PRIMER\n**Concepte**\n<table><tr><td>Art. 1</td><td>d&#x27;un</td></tr></table>"

    # ACT
    cleaned = clean(text)

    # ASSERT
    assert cleaned == "## CAPÍTOL PRIMER **Concepte** Art. 1 d'un"


def test_paragraphs_follow_the_line_breaks_of_the_model():
    # ARRANGE
    text = "3.2. Fontaneria: reparació\n3.3. Fusteria: petits\n\narranjaments"

    # ACT
    found = paragraphs(text)

    # ASSERT
    assert found == [["3.2.", "Fontaneria:", "reparació"], ["3.3.", "Fusteria:", "petits"], ["arranjaments"]]


def test_paragraphs_drop_a_latex_block_that_spans_several_lines():
    # ARRANGE
    text = "-]-\n\n$$\n\\frac{1}{2} \\left( \\frac{1}{2} \\left(\n\\frac{1}{2}"

    # ACT
    found = paragraphs(text)

    # ASSERT
    assert found == [["-]-"]]


def test_a_reading_made_of_repeated_trigrams_is_a_loop():
    # ARRANGE
    tokens = ("1 2 ( " * 30).split()

    # ACT
    looped = is_loop(tokens)

    # ASSERT
    assert looped


def test_legal_text_that_repeats_a_phrase_is_not_a_loop():
    # ARRANGE
    words = [f"paraula{i}" for i in range(80)]
    tokens = [w for i in range(0, 80, 10) for w in words[i : i + 10] + ["de", "la", "propiedad"]]

    # ACT
    looped = is_loop(tokens)

    # ASSERT
    assert not looped


def test_region_text_keeps_the_paragraph_of_each_word():
    # ARRANGE
    text = "Art. 1. La via publica\nArt. 2. El gual"

    # ACT
    region = region_text(text)

    # ASSERT
    assert region.tokens == ["Art.", "1.", "La", "via", "publica", "Art.", "2.", "El", "gual"]
    assert region.paragraph_of == [0, 0, 0, 0, 0, 1, 1, 1, 1]
    assert region.source == "primary"


def test_region_text_keeps_the_box_of_each_paragraph():
    # ARRANGE
    text = "Art. 1. La via publica\nArt. 2. El gual"
    boxes = ((0.0, 10.0, 100.0, 20.0), (0.0, 30.0, 100.0, 40.0))

    # ACT
    region = region_text(text, boxes)

    # ASSERT
    assert region.paragraph_boxes == boxes


def test_a_reading_in_a_loop_gives_no_text():
    # ARRANGE
    text = "1 2 ( " * 30

    # ACT
    region = region_text(text)

    # ASSERT
    assert region.tokens == [] and region.source == "none"


def test_no_reading_gives_no_text():
    # ARRANGE
    text = "<table></table>"

    # ACT
    region = region_text(text)

    # ASSERT
    assert region.tokens == [] and region.source == "none"
