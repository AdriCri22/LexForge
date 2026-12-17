"""API pública: una interfaz y una implementación que convierte una imagen en Markdown."""

from __future__ import annotations

import pytest

import ocr
from ocr import OcrEngine, OcrReader
from ocr.internal.models import Line, Word
from ocr.internal.page import RegionReading
from ocr.internal.reader import render_markdown
from ocr.internal.regions import LayoutBlock, PageRegion
from ocr.internal.spacing import SpacedParagraph


def _paragraph(text: str, indent: int = 0, blank_lines: int = 0) -> SpacedParagraph:
    box = (0.0, 0.0, 100.0, 10.0)
    line = Line(words=[Word(text, box)], bbox=box)
    return SpacedParagraph(lines=[line], indent=indent, space_before=blank_lines > 0, blank_lines=blank_lines)


def _region(kind: str, paragraphs: list[SpacedParagraph]) -> RegionReading:
    block = LayoutBlock("text", (0.0, 0.0, 100.0, 100.0), 1.0, 1)
    reading = RegionReading(PageRegion(kind, [block], order=1), None, [p.lines[0] for p in paragraphs])
    reading.paragraphs = paragraphs
    return reading


def test_the_package_exposes_only_the_interface_and_its_implementation():
    # ARRANGE
    package = ocr

    # ACT
    exposed = set(package.__all__)

    # ASSERT
    assert exposed == {"OcrReader", "OcrEngine"}
    assert issubclass(OcrEngine, OcrReader)
    assert [name for name in vars(OcrEngine) if not name.startswith("_")] == ["read"]


def test_the_interface_cannot_be_used_without_an_implementation():
    # ARRANGE
    interface = OcrReader

    # ACT
    with pytest.raises(TypeError) as error:
        interface()

    # ASSERT
    assert "read" in str(error.value)


def test_a_paragraph_continuing_in_the_next_column_is_joined():
    # ARRANGE
    regions = [
        _region("column", [_paragraph("L'Ajuntament té competència plena per a intervenir per mitjà de disposicions generals", indent=1)]),
        _region("column", [_paragraph("i d'actes individuals, en l'autorització i control de les activitats", indent=0)]),
    ]

    # ACT
    markdown = render_markdown(regions)

    # ASSERT
    assert markdown == (
        "   L'Ajuntament té competència plena per a intervenir per mitjà de disposicions "
        "generals i d'actes individuals, en l'autorització i control de les activitats\n"
    )


def test_a_hyphenated_word_continuing_in_the_next_column_is_joined_without_the_hyphen():
    # ARRANGE
    regions = [
        _region("column", [_paragraph("En la qualificació i valoració del compli-", indent=1)]),
        _region("column", [_paragraph("ment de les condicions establertes", indent=0)]),
    ]

    # ACT
    markdown = render_markdown(regions)

    # ASSERT
    assert markdown == "   En la qualificació i valoració del compliment de les condicions establertes\n"


def test_a_paragraph_after_a_merge_keeps_its_own_blank_lines():
    # ARRANGE
    regions = [
        _region("column", [_paragraph("disposicions generals", indent=1)]),
        _region(
            "column",
            [
                _paragraph("i d'actes individuals en la mateixa columna", indent=0),
                _paragraph("Un altre paràgraf separa amb línia en blanc.", indent=0, blank_lines=1),
            ],
        ),
    ]

    # ACT
    markdown = render_markdown(regions)

    # ASSERT
    assert markdown == (
        "   disposicions generals i d'actes individuals en la mateixa columna\n\n"
        "Un altre paràgraf separa amb línia en blanc.\n"
    )


def test_a_closed_sentence_in_a_column_keeps_the_blank_line_between_parts():
    # ARRANGE
    regions = [
        _region("column", [_paragraph("Primer paràgraf tancat.", indent=0)]),
        _region("column", [_paragraph("Segon paràgraf en una altra columna.", indent=0)]),
    ]

    # ACT
    markdown = render_markdown(regions)

    # ASSERT
    assert markdown == "Primer paràgraf tancat.\n\nSegon paràgraf en una altra columna.\n"


def test_markdown_has_the_parts_in_order_with_indent_and_measured_blank_lines():
    # ARRANGE
    regions = [
        _region("header", [_paragraph("BUTLLETÍ OFICIAL")]),
        _region("column", [_paragraph("Article 1"), _paragraph("1. Objecte.", indent=1, blank_lines=1)]),
        _region("footer", []),
    ]

    # ACT
    markdown = render_markdown(regions)

    # ASSERT
    assert markdown == "BUTLLETÍ OFICIAL\n\nArticle 1\n\n   1. Objecte.\n"
