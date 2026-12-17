"""Tests de la rejilla de columnas, la numeración de artículos y el ruido OCR.

Cubren los fallos detectados en el corpus real: columnas fusionadas en
páginas de boletín, artículos perdidos por
errores de OCR en la cifra y títulos de artículo contaminados.
"""

from __future__ import annotations

import pytest
from line_factory import make_line

from lexforge.internal.domain.article_headings import (
    _correct_article_sequence as correct_article_sequence,
)
from lexforge.internal.domain.article_headings import (
    _match_article as match_article,
)
from lexforge.internal.domain.boilerplate import (
    _is_running_header_line as is_running_header_line,
)
from lexforge.internal.domain.boilerplate import (
    _looks_masthead as looks_masthead,
)
from lexforge.internal.domain.boilerplate import (
    matches_exact_masthead,
)
from lexforge.internal.domain.layout import (
    _row_major_order as row_major_order,
)
from lexforge.internal.domain.layout import (
    line_columns,
)
from lexforge.internal.domain.models import ArticleMatch, Line, Para, Word
from lexforge.internal.domain.paragraphs import _merge_column_flow as merge_column_flow
from lexforge.internal.domain.structure import parse_structure
from lexforge.internal.infrastructure.markdown import render_markdown


def _column_page(xs, page_width=595.0, rows=12):
    """Página sintética con una línea por (columna, fila)."""
    lines = []
    for row in range(rows):
        for index, x in enumerate(xs):
            lines.append(
                make_line(
                    f"Texto de la columna {index} fila {row} con longitud suficiente",
                    x=x,
                    y=40 + row * 12.0,
                    width=150,
                )
            )
    return lines


def test_line_columns_detects_three_columns():
    # ARRANGE
    lines = _column_page([50, 220, 390])

    # ACT
    columns = line_columns(lines, 595)

    # ASSERT
    assert len(columns) == 3
    assert columns[0][0] <= 50 <= columns[0][1]
    assert columns[1][0] <= 220 <= columns[1][1]
    assert columns[2][0] <= 390 <= columns[2][1]


def test_article_ordinal_suffix_is_consumed():
    # ARRANGE
    text = "ARTICLE 6è."

    # ACT
    match = match_article(text, None)

    # ASSERT
    assert match is not None
    assert match.num == 6
    assert match.body in ("", ".")


def test_article_with_inline_body():
    # ARRANGE
    text = "Art. 82. 1.El pas a la segona activitat es definitiu"

    # ACT
    match = match_article(text, None)

    # ASSERT
    assert match is not None
    assert match.num == 82
    assert match.body.startswith("El pas")


def test_article_reference_with_decimal_is_not_a_heading():
    # ARRANGE
    text = "Artículo 65.1 del Reglament"

    # ACT
    match = match_article(text, 60)

    # ASSERT
    assert match is None


def test_unreadable_article_number_falls_back_to_sequence():
    # ARRANGE
    text = "ARTICLE Ze."

    # ACT
    match = match_article(text, 6)

    # ASSERT
    assert match is not None and match.num == 7


def test_unreadable_article_number_with_symbol_falls_back_to_sequence():
    # ARRANGE
    text = "ARTICLE $7è."

    # ACT
    match = match_article(text, 66)

    # ASSERT
    assert match is not None and match.num == 67


def test_sequence_correction_fixes_extra_digit():
    # ARRANGE
    match = ArticleMatch(98, "", "", "")
    text = "ARTICLE 98,"

    # ACT
    corrected = correct_article_sequence(match, 8, text)

    # ASSERT
    assert corrected.num == 9


def test_sequence_correction_keeps_real_consecutive_numbers():
    # ARRANGE
    match = ArticleMatch(66, "", "", "")
    text = "ARTICLE 66è."

    # ACT
    corrected = correct_article_sequence(match, 65, text)

    # ASSERT
    assert corrected.num == 66


def test_sequence_correction_ignores_legitimate_gap():
    # ARRANGE
    match = ArticleMatch(15, "", "", "")
    text = "Art. 15.-"

    # ACT
    corrected = correct_article_sequence(match, 13, text)

    # ASSERT
    assert corrected.num == 15


@pytest.mark.parametrize(
    "text",
    [
        "BUTLLETÍ OFICIAL DE LA PROVÍNCIA DE BARCELONA",
        "BUTELETI OFICIAL DE LA PROVINCIA DE BARCELONA",
        "Administración Local",
    ],
)
def test_masthead_variants_are_recognised(text):
    # ARRANGE
    header = text

    # ACT
    is_masthead = looks_masthead(header)

    # ASSERT
    assert is_masthead


@pytest.mark.parametrize(
    "text",
    [
        "Núm. 37 / Pàg. 27",
        "Núm. 37 / Pàg, 27",
        "Núm. 37 / Pàg: 28",
        "Núm. 37 / Pag 26",
        "nº 12 / pág. 4",
    ],
)
def test_running_issue_line_is_recognised_despite_ocr_punctuation(text):
    # ARRANGE
    header = text

    # ACT
    is_header = is_running_header_line(header)

    # ASSERT
    assert is_header


def test_running_issue_line_rejects_ordinary_text():
    # ARRANGE
    header = "Núm. 37 de la pàgina 27"

    # ACT
    is_header = is_running_header_line(header)

    # ASSERT
    assert not is_header


def test_body_mention_is_not_an_exact_masthead():
    """Una mención dentro del cuerpo no es cabecera: solo se elimina en las
    bandas superior/inferior, y la comprobación incondicional es exacta."""
    # ARRANGE
    body = "La publicació al BUTLLETÍ OFICIAL de la província"

    # ACT
    is_masthead = matches_exact_masthead(body)

    # ASSERT
    assert not is_masthead


def test_column_flow_joins_sentence_split_across_columns():
    # ARRANGE
    paragraphs = [
        Para(
            "Article 5. Davant d'una acció que suposi un deteriorament dels",
            0,
            (0, 0, 0, 0),
            kind="heading",
        ),
        Para("elements del mobiliari urbà de", 0, (0, 0, 0, 0)),
        Para("la via pública, els agents municipals estan facultats.", 0, (0, 0, 0, 0)),
    ]

    # ACT
    merged = merge_column_flow(paragraphs)

    # ASSERT
    assert len(merged) == 1
    assert merged[0].text.endswith(
        "mobiliari urbà de la via pública, els agents municipals estan facultats."
    )


def test_joined_column_flow_renders_article_heading_and_body():
    # ARRANGE
    paragraphs = [
        Para(
            "Article 5. Davant d'una acció que suposi un deteriorament dels",
            0,
            (0, 0, 0, 0),
            kind="heading",
        ),
        Para("elements del mobiliari urbà de", 0, (0, 0, 0, 0)),
        Para("la via pública, els agents municipals estan facultats.", 0, (0, 0, 0, 0)),
    ]

    # ACT
    markdown = render_markdown(parse_structure(merge_column_flow(paragraphs), "T", "ca"))

    # ASSERT
    assert "#### Article 5." in markdown
    assert "facultats." in markdown


def test_article_heading_is_not_a_municipality():
    # ARRANGE
    paragraphs = [
        Para("Article 26", 0, (0, 0, 0, 0), kind="heading"),
        Para("Resolució", 0, (0, 0, 0, 0), kind="heading"),
        Para("L'informe emès per la Ponència Municipal es remetrà.", 0, (0, 0, 0, 0)),
    ]

    # ACT
    markdown = render_markdown(parse_structure(paragraphs, "T", "ca"))

    # ASSERT
    assert "#### Article 26." in markdown
    assert "\n## Article 26" not in markdown


def test_rows_with_slightly_different_heights_keep_horizontal_order():
    """Vision a veces da alturas distintas a fragmentos de la misma fila."""
    # ARRANGE
    lines = [
        Line(
            words=[Word("primera", (50, 100, 120, 110))],
            bbox=(50, 100, 120, 110),
            group=0,
        ),
        Line(
            words=[Word("segunda", (130, 101, 200, 109))],
            bbox=(130, 101, 200, 109),
            group=0,
        ),
    ]

    # ACT
    ordered = row_major_order(lines)

    # ASSERT
    assert [line.text for line in ordered] == ["primera", "segunda"]
