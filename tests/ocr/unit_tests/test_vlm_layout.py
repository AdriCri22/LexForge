"""Renglones de un detector y reparto del texto VLM en ellos."""
from __future__ import annotations

import pytest

from ocr.internal.vlm_layout import assign, fit_paragraphs, place_text, rows_from_boxes
from ocr.internal.vlm_text import RegionText


def _text(paragraph_lengths: list[int], word: str = "abcdefghi") -> RegionText:
    tokens, paragraph_of = [], []
    for paragraph, count in enumerate(paragraph_lengths):
        tokens += [word] * count
        paragraph_of += [paragraph] * count
    return RegionText(tokens, paragraph_of, "both")


def test_each_paragraph_takes_the_rows_whose_width_fits_its_characters():
    # ARRANGE
    widths, sizes = [100, 100, 40, 100, 30], [240, 130]

    # ACT
    spans = fit_paragraphs(widths, sizes)

    # ASSERT
    assert spans == [(0, 3), (3, 5)]


def test_more_paragraphs_than_rows_cannot_be_fitted():
    # ARRANGE
    widths, sizes = [100], [10, 10]

    # ACT
    with pytest.raises(ValueError) as error:
        fit_paragraphs(widths, sizes)

    # ASSERT
    assert "2 párrafos" in str(error.value)


def test_no_word_crosses_a_paragraph_break_and_the_order_is_kept():
    # ARRANGE
    widths, text = [100, 100, 40, 100, 30], _text([24, 13])

    # ACT
    owners = assign(widths, text)

    # ASSERT
    assert owners == sorted(owners)
    assert max(owners[:24]) == 2 and min(owners[24:]) == 3


def test_a_region_with_more_paragraphs_than_rows_goes_as_one_paragraph():
    # ARRANGE
    widths, text = [100], _text([1, 1, 1])

    # ACT
    owners = assign(widths, text)

    # ASSERT
    assert owners == [0, 0, 0]


def test_block_limits_keep_each_paragraph_inside_its_block_rows():
    # ARRANGE
    widths, sizes = [100] * 6, [300, 300]

    # ACT
    spans = fit_paragraphs(widths, sizes, [(0, 4), (4, 6)])

    # ASSERT
    assert len(spans) == 2
    assert 0 <= spans[0][0] < spans[0][1] <= 4
    assert spans[1] == (4, 6)
    assert fit_paragraphs(widths, sizes, [(3, 6), (0, 2)]) == []


def test_block_boxes_constrain_the_paragraph_rows():
    # ARRANGE
    boxes = [(0, 0, 100, 10, 0.9), (0, 30, 100, 40, 0.9), (0, 60, 100, 70, 0.9)]
    rows = rows_from_boxes(boxes, (0, 0), 1.0, 0)
    text = RegionText(
        ["A"] * 20 + ["B"] * 2,
        [0] * 20 + [1] * 2,
        "primary",
        ((0, -1, 100, 12), (0, 19, 100, 72)),
    )

    # ACT
    lines = place_text(rows, text)

    # ASSERT
    assert lines[0].paragraph == 0
    assert all(line.paragraph == 1 for line in lines[1:])


def test_rows_drop_rules_dots_and_stamps_and_join_pieces_of_the_same_row():
    # ARRANGE
    boxes = [
        (60, 0, 160, 20, 0.9),    # segundo trozo del primer renglón
        (0, 1, 50, 21, 0.8),      # primer trozo del primer renglón
        (0, 40, 120, 60, 0.9),    # segundo renglón
        (200, 0, 203, 80, 0.5),   # raya vertical
        (10, 70, 14, 74, 0.5),    # punto
        (0, 100, 300, 300, 0.7),  # sello
    ]

    # ACT
    rows = rows_from_boxes(boxes, offset=(10, 20), scale=0.5, group=1)

    # ASSERT
    assert [row.bbox for row in rows] == [(5.0, 10.0, 85.0, 20.5), (5.0, 30.0, 65.0, 40.0)]
    assert all(row.group == 1 for row in rows)


def test_placed_text_keeps_the_paragraph_of_each_row():
    # ARRANGE
    boxes = [
        (0, 0, 100, 10, 0.9),
        (0, 20, 100, 30, 0.9),
        (0, 40, 100, 50, 0.9),
        (0, 60, 100, 70, 0.9),
    ]
    rows = rows_from_boxes(boxes, (0, 0), 1.0, 0)
    text = RegionText(["Article", "1.", "Objecte", "general"], [0, 0, 1, 1], "both")

    # ACT
    lines = place_text(rows, text)

    # ASSERT
    assert [line.paragraph for line in lines] == [0, 0, 1, 1]


def test_placed_text_keeps_every_word_in_order_and_drops_empty_rows():
    # ARRANGE
    rows = rows_from_boxes([(0, 0, 100, 10, 0.9), (0, 20, 100, 30, 0.9), (0, 40, 100, 50, 0.9)], (0, 0), 1.0, 0)
    text = RegionText(["Article", "1.", "Objecte"], [0, 0, 0], "both")

    # ACT
    lines = place_text(rows, text)

    # ASSERT
    assert " ".join(line.text for line in lines) == "Article 1. Objecte"
    assert len(lines) <= 3 and all(line.text for line in lines)
