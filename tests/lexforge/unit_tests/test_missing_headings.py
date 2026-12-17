"""Tests del artículo 56 de Neteja: encabezado perdido por el OCR y marcador
``-20`` que en realidad era un ``2.``."""

from __future__ import annotations

from lexforge.internal.domain.article_headings import (
    _looks_like_restarted_article as looks_like_restarted_article,
)
from lexforge.internal.domain.models import Line, Para, Word
from lexforge.internal.domain.paragraphs import _fix_line_marker as fix_line_marker
from lexforge.internal.domain.structure import parse_structure
from lexforge.internal.infrastructure.markdown import render_markdown


def test_restarted_article_detected():
    # ARRANGE
    text = "1. Per tal que les brosses domiciliàries..."

    # ACT
    rest = looks_like_restarted_article(
        text,
        last_article=55,
        article_numbers={1, 2, 3},
        last_marker_kind="numeric",
        gap=40.0,
        body_size=10.0,
    )

    # ASSERT
    assert rest == "Per tal que les brosses domiciliàries..."


def test_restart_needs_previous_article():
    # ARRANGE
    text = "1. Text"

    # ACT
    rest = looks_like_restarted_article(
        text, None, {1, 2}, "numeric", 40.0, 10.0
    )

    # ASSERT
    assert rest is None


def test_restart_needs_numeric_previous_marker():
    # ARRANGE
    text = "1. Text"

    # ACT
    rest = looks_like_restarted_article(
        text, 55, {1, 2}, "alpha", 40.0, 10.0
    )

    # ASSERT
    assert rest is None


def test_restart_needs_completed_numbering():
    # ARRANGE
    text = "1. Text"

    # ACT
    rest = looks_like_restarted_article(
        text, 55, {1}, "numeric", 40.0, 10.0
    )

    # ASSERT
    assert rest is None


def test_restart_needs_big_gap():
    # ARRANGE
    text = "1. Text"

    # ACT
    rest = looks_like_restarted_article(
        text, 55, {1, 2}, "numeric", 5.0, 10.0
    )

    # ASSERT
    assert rest is None


def test_restart_requires_capital_after_marker():
    # ARRANGE
    text = "1. per tal que..."

    # ACT
    rest = looks_like_restarted_article(
        text, 55, {1, 2}, "numeric", 40.0, 10.0
    )

    # ASSERT
    assert rest is None


def test_parse_inserts_missing_article_heading():
    # ARRANGE
    paragraphs = [
        Para("Article 55.", 0, (0, 0, 100, 10), kind="heading"),
        Para("1. Primer apartat.", 0, (0, 10, 100, 20)),
        Para("2. Segon apartat.", 0, (0, 20, 100, 30)),
        Para("3. Tercer apartat.", 0, (0, 30, 100, 40)),
        Para("1. Per tal que les brosses siguin retirades.", 0, (0, 80, 100, 90)),
    ]

    # ACT
    markdown = render_markdown(parse_structure(paragraphs, "T", "ca", body_size=10))

    # ASSERT
    assert "#### Article 55." in markdown
    assert "#### Article 56." in markdown
    assert "   1. Per tal que les brosses siguin retirades." in markdown


def test_parse_does_not_insert_without_gap():
    # ARRANGE
    paragraphs = [
        Para("Article 55.", 0, (0, 0, 100, 10), kind="heading"),
        Para("1. Primer apartat.", 0, (0, 10, 100, 20)),
        Para("2. Segon apartat.", 0, (0, 20, 100, 30)),
        Para("1. Per tal que les brosses siguin retirades.", 0, (0, 32, 100, 42)),
    ]

    # ACT
    markdown = render_markdown(parse_structure(paragraphs, "T", "ca", body_size=10))

    # ASSERT
    assert "#### Article 56." not in markdown


def test_misread_marker_is_fixed():
    # ARRANGE
    line = Line(
        words=[Word("-20 L'Ajuntament podrà establir", (0, 0, 100, 10))],
        bbox=(0, 0, 100, 10),
    )

    # ACT
    fix_line_marker(line)

    # ASSERT
    assert line.text == "2. L'Ajuntament podrà establir"


def test_misread_marker_ignores_amounts():
    # ARRANGE
    line = Line(
        words=[Word("-20.000 pessetes", (0, 0, 100, 10))],
        bbox=(0, 0, 100, 10),
    )

    # ACT
    fix_line_marker(line)

    # ASSERT
    assert line.text == "-20.000 pessetes"
