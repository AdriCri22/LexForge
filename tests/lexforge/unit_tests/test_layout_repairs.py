from __future__ import annotations

import pytest
from line_factory import make_line

from lexforge.internal.domain.layout import _row_major_order as row_major_order
from lexforge.internal.domain.line_classification import (
    _is_heading_line as is_heading_line,
)
from lexforge.internal.domain.models import Para
from lexforge.internal.domain.paragraphs import _fix_line_marker as fix_line_marker
from lexforge.internal.domain.structure import parse_structure
from lexforge.internal.infrastructure.pdf_mupdf import extract_native_lines


def _para(text: str, kind: str = "body", y: float = 100) -> Para:
    return Para(text=text, page=0, bbox=(50, y, 300, y + 10), size=10, kind=kind)


def test_row_major_order_does_not_mergeoverlapping_lines():
    # ARRANGE
    first = make_line("primera", y=217, height=13)
    second = make_line("segona", y=224, height=16)
    third = make_line("tercera", y=234, height=14)
    for line in (first, second, third):
        line.group = 0

    # ACT
    ordered = row_major_order([first, second, third])

    # ASSERT
    assert [line.text for line in ordered] == ["primera", "segona", "tercera"]


def test_section_title_on_next_line_is_attached():
    # ARRANGE
    paragraphs = [
        _para("Secció 1", kind="heading", y=100),
        _para("De la denegació inicial per a qualsevol activitat", y=112),
        _para("Article 24", kind="heading", y=124),
        _para("Text.", y=136),
    ]

    # ACT
    doc = parse_structure(paragraphs, "Document", "ca", 10)

    # ASSERT
    assert doc.blocks[0].role == "seccion"
    assert doc.blocks[0].text == (
        "Secció 1 De la denegació inicial per a qualsevol activitat"
    )


def test_announcement_word_can_be_an_article_title():
    # ARRANGE
    paragraphs = [
        _para("Article 26", kind="heading", y=100),
        _para("Resolució", kind="heading", y=112),
        _para("Text.", y=124),
    ]

    # ACT
    doc = parse_structure(paragraphs, "Document", "ca", 10)

    # ASSERT
    assert doc.blocks[0].role == "articulo"
    assert doc.blocks[0].text == "Article 26. Resolució"
    assert not any(
        block.role == "announcement" and block.text == "Resolució"
        for block in doc.blocks
    )


def test_misread_t_marker_becomes_number_one():
    # ARRANGE
    line = make_line("T. Respecte a la Memòria: Estarà en concordança...")

    # ACT
    fix_line_marker(line)

    # ASSERT
    assert line.text.startswith("1. Respecte a la Memòria")


def test_parenthetical_continuation_is_not_a_heading():
    # ARRANGE
    line = make_line("Tes OO.MM.).", size=10.1)

    # ACT
    is_heading = is_heading_line(line, body_size=8.0)

    # ASSERT
    assert not is_heading


def test_signature_block_lines_are_not_split_by_indentation(tmp_path):
    """La capa nativa partea la firma en fragmentos; no deben leerse como columnas."""
    # ARRANGE
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "firmas.pdf"
    document = fitz.open()
    page = document.new_page(width=385, height=567)
    page.insert_text((51, 70), "Mando a todos los", fontsize=9)
    page.insert_text((133, 70), "españoles, particulares y autoridades", fontsize=9)
    page.insert_text((51, 82), "guarden y hagan", fontsize=9)
    page.insert_text((124, 82), "guardar esta Constitución", fontsize=9)
    page.insert_text((153, 100), "JUAN CARLOS", fontsize=9)
    page.insert_text((131, 118), "El Presidente de las Cortes", fontsize=9)
    page.insert_text((124, 136), "ANTONIO HERNÁNDEZ GIL", fontsize=9)
    document.save(path)
    document.close()
    document = fitz.open(path)

    # ACT
    lines = extract_native_lines(document[0], 0)

    # ASSERT
    texts = [line.text for line in lines]
    assert "Mando a todos los españoles, particulares y autoridades" in texts
    assert "guarden y hagan guardar esta Constitución" in texts
    assert {line.group for line in lines} == {0}
    document.close()
