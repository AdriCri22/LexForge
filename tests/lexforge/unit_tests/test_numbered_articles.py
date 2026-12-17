"""Tests de la detección de artículos sin la palabra "Artículo" (serie 1..N)."""

from __future__ import annotations

from lexforge.internal.domain.models import Para
from lexforge.internal.domain.structure import parse_structure
from lexforge.internal.infrastructure.markdown import render_markdown


def _paragraph(text: str, kind: str = "list") -> Para:
    return Para(text, 0, (0, 0, 0, 0), kind=kind)


def _long(n: int) -> str:
    return (
        f"El titular de la llicència haurà de complir la norma número {n} "
        "d'aquesta ordenança i les disposicions que la desenvolupin."
    )


def _articles(markdown: str) -> list[str]:
    return [line for line in markdown.splitlines() if line.startswith("#### ")]


def test_numbered_series_becomes_articles():
    # ARRANGE
    paragraphs = [_paragraph(f"{n}. {_long(n)}") for n in range(1, 7)]

    # ACT
    markdown = render_markdown(parse_structure(paragraphs, "T", "ca"))

    # ASSERT
    assert _articles(markdown) == [f"#### Article {n}." for n in range(1, 7)]
    assert "la norma número 3" in markdown
    assert "#### Article 3.\n\nEl titular" in markdown


def test_short_rest_becomes_article_title():
    # ARRANGE
    paragraphs = [
        _paragraph("1. Objecte"),
        _paragraph("2. Àmbit d'aplicació"),
        _paragraph("3. Vigència"),
        _paragraph("4. Règim"),
        _paragraph("5. Infraccions"),
    ]

    # ACT
    markdown = render_markdown(parse_structure(paragraphs, "T", "ca"))

    # ASSERT
    assert "#### Article 1. Objecte" in markdown
    assert "#### Article 5. Infraccions" in markdown


def test_series_shorter_than_five_is_not_articles():
    # ARRANGE
    paragraphs = [_paragraph(f"{n}. {_long(n)}") for n in range(1, 5)]

    # ACT
    markdown = render_markdown(parse_structure(paragraphs, "T", "ca"))

    # ASSERT
    assert _articles(markdown) == []


def test_series_with_gap_is_not_articles():
    # ARRANGE
    paragraphs = [_paragraph(f"{n}. {_long(n)}") for n in (1, 2, 4, 5, 6)]

    # ACT
    markdown = render_markdown(parse_structure(paragraphs, "T", "ca"))

    # ASSERT
    assert _articles(markdown) == []


def test_document_with_real_article_headings_keeps_lists():
    # ARRANGE
    paragraphs = [
        _paragraph("Article 1.", kind="heading"),
        _paragraph("Objecte"),
        _paragraph("1. Primera regla de la llista."),
        _paragraph("2. Segona regla de la llista."),
        _paragraph("3. Tercera regla de la llista."),
        _paragraph("4. Quarta regla de la llista."),
        _paragraph("5. Cinquena regla de la llista."),
    ]

    # ACT
    markdown = render_markdown(parse_structure(paragraphs, "T", "ca"))

    # ASSERT
    assert _articles(markdown) == ["#### Article 1. Objecte"]
    assert "   1. Primera regla de la llista." in markdown


def test_numbering_language_uses_articulo_in_spanish():
    # ARRANGE
    paragraphs = [_paragraph(f"{n}. {_long(n)}") for n in range(1, 6)]

    # ACT
    markdown = render_markdown(parse_structure(paragraphs, "T", "es"))

    # ASSERT
    assert markdown.count("#### Artículo ") == 5
    assert "#### Article " not in markdown
