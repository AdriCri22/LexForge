"""Unión de líneas: reconstrucción del corte sin reescribir palabras.

Solo se elimina el guión cuando hay evidencia de corte (guion al final de
línea y continuación en minúscula o en versales partidas). El resto de casos
conserva el carácter que el documento muestra.
"""

from __future__ import annotations

import pytest

from lexforge.internal.domain.models import Para
from lexforge.internal.domain.paragraphs import join_physical_lines, merge_cross_page


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        (["la supervi-", "sió municipal"], "la supervisió municipal"),
        (["adminis-", "tració local"], "administració local"),
        (["ADMINIS-", "TRACIÓ LOCAL"], "ADMINISTRACIÓ LOCAL"),
        (["vice-", "President"], "vice-President"),
        (["1990-", "1995"], "1990-1995"),
        (["Art. 5-", "6"], "Art. 5-6"),
        (["servei muni-", ": cipal"], "servei municipal"),
        (["la frase", "- nal"], "la frase nal"),
        (["classificada", "la industrial"], "classificada la industrial"),
    ],
)
def test_line_join_cases(lines, expected):
    # ARRANGE
    texts = lines

    # ACT
    result = join_physical_lines(texts)

    # ASSERT
    assert result == expected


def test_soft_hyphen_is_removed_without_space():
    # ARRANGE
    texts = ["la irretroactivi\u00ad", "dad de la norma"]

    # ACT
    result = join_physical_lines(texts)

    # ASSERT
    assert result == "la irretroactividad de la norma"


def test_unicode_hyphen_is_a_cut():
    # ARRANGE
    texts = ["la supervi\u2010", "sió municipal"]

    # ACT
    result = join_physical_lines(texts)

    # ASSERT
    assert result == "la supervisió municipal"


def test_en_dash_is_preserved():
    # ARRANGE
    texts = ["el període 1990\u2013", "1995"]

    # ACT
    result = join_physical_lines(texts)

    # ASSERT
    assert result == "el període 1990\u20131995"


def test_em_dash_is_preserved():
    # ARRANGE
    texts = ["el termini\u2014", "sens perjudici"]

    # ACT
    result = join_physical_lines(texts)

    # ASSERT
    assert result == "el termini\u2014 sens perjudici"


def test_space_before_hyphen_keeps_the_hyphen():
    # ARRANGE
    texts = ["primer apartat -", "continuació"]

    # ACT
    result = join_physical_lines(texts)

    # ASSERT
    assert result == "primer apartat - continuació"


def test_hyphen_joins_are_counted():
    # ARRANGE
    stats = {"hyphen_joins": 0}

    # ACT
    join_physical_lines(["la supervi-", "sió"], stats=stats)

    # ASSERT
    assert stats["hyphen_joins"] == 1


def test_cross_page_hyphen_is_joined():
    # ARRANGE
    paragraphs = [
        Para("La norma regula la supervi-", 0, (0, 0, 100, 10), pages=(0, 0)),
        Para("sió dels centres.", 1, (0, 0, 100, 10)),
    ]

    # ACT
    merged = merge_cross_page(paragraphs)

    # ASSERT
    assert len(merged) == 1
    assert merged[0].text == "La norma regula la supervisió dels centres."


def test_cross_page_word_without_hyphen_keeps_a_space():
    # ARRANGE
    paragraphs = [
        Para("La norma regula els", 0, (0, 0, 100, 10), pages=(0, 0)),
        Para("centres educatius.", 1, (0, 0, 100, 10)),
    ]

    # ACT
    merged = merge_cross_page(paragraphs)

    # ASSERT
    assert merged[0].text == "La norma regula els centres educatius."
