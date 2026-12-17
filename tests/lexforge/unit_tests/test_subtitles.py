"""Subtítulos: un título corto en su propia línea no se pega al cuerpo."""

from __future__ import annotations

from line_factory import make_line

from lexforge.internal.domain.paragraphs import _should_break as should_break
from lexforge.internal.domain.paragraphs import build_paragraphs


def test_subtitle_line_breaks_before_body():
    # ARRANGE
    subtitle = make_line("Competència municipal", x=55, y=703, width=88)
    body = make_line("L'Ajuntament té competència plena per a", x=62, y=716, width=159)

    # ACT
    breaks = should_break(
        subtitle,
        body,
        current=[subtitle],
        text_width=166,
        body_size=7.5,
        pitch=8,
    )

    # ASSERT
    assert breaks


def test_normal_continuation_does_not_break():
    # ARRANGE
    first = make_line(
        "La present ordenança té per objecte regular la", x=50, y=100, width=250
    )
    second = make_line("conservació dels espais verds municipals", x=50, y=112, width=230)

    # ACT
    breaks = should_break(
        first,
        second,
        current=[first],
        text_width=250,
        body_size=9,
        pitch=12,
    )

    # ASSERT
    assert not breaks


def test_subtitle_becomes_its_own_paragraph():
    # ARRANGE
    lines = [
        make_line("Article 2", x=54, y=694, width=32),
        make_line("Competència municipal", x=55, y=703, width=88),
        make_line("L'Ajuntament té competència plena per a", x=62, y=716, width=159),
        make_line("intervenir per mitjà de disposicions generals", x=54, y=723, width=167),
    ]

    # ACT
    texts = [paragraph.text for paragraph in build_paragraphs(
        lines, page_width=595, body_size=7.5
    )]

    # ASSERT
    assert "Competència municipal" in texts
    assert any(text.startswith("L'Ajuntament té") for text in texts)
