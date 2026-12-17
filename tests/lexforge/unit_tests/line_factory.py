"""Líneas sintéticas para los tests unitarios de ``lexforge``."""

from __future__ import annotations

from lexforge.internal.domain.models import Line, Word


def make_line(
    text: str,
    x: float = 50,
    y: float = 100,
    width: float = 250,
    height: float = 11,
    size: float = 10,
    bold: bool = False,
    page: int = 0,
) -> Line:
    word = Word(text=text, bbox=(x, y, x + width, y + height))
    return Line(
        words=[word],
        bbox=(x, y, x + width, y + height),
        size=size,
        bold=bold,
        page=page,
    )