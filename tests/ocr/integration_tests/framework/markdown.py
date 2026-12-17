"""El Markdown que devuelve ``OcrEngine.read``, línea a línea.

Es el contrato del formato de salida que comprueban las pruebas: un párrafo por
línea, la sangría en espacios (``INDENT_WIDTH`` por nivel) y una línea en blanco
donde la imagen deja hueco entre párrafos o empieza otra parte de la página.
"""

from __future__ import annotations

from dataclasses import dataclass

INDENT_WIDTH = 3


@dataclass(frozen=True)
class MarkdownLine:
    """Línea con texto del Markdown: su nivel de sangría y si va tras una línea en blanco."""

    number: int
    text: str
    level: int
    blank_before: bool

    @classmethod
    def parse(cls, markdown: str) -> list[MarkdownLine]:
        """Las líneas con texto, numeradas desde 1 como en el fichero."""
        lines: list[MarkdownLine] = []
        blank = False
        for number, raw in enumerate(markdown.splitlines(), start=1):
            if not raw.strip():
                blank = True
                continue
            spaces = len(raw) - len(raw.lstrip(" "))
            lines.append(cls(number, raw.strip(), spaces // INDENT_WIDTH, blank))
            blank = False
        return lines
