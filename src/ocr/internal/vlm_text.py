"""Texto de una parte de la página leído por Surya OCR 2.5.

Surya devuelve texto plano por líneas; aquí se limpia (tablas HTML, entidades,
bloques LaTeX), se separa en párrafos y se descarta una lectura que entra en
bucle de generación.
"""
from __future__ import annotations

import html
import re
from collections.abc import Sequence
from dataclasses import dataclass

Box = tuple[float, float, float, float]

# Una lectura hecha casi solo de trigramas repetidos es un bucle de generación.
# El texto jurídico repite frases ("de la propiedad"), pero más del 80 % de sus
# trigramas son distintos.
LOOP_NGRAM = 3
LOOP_MIN_GRAMS = 20
LOOP_MAX_UNIQUE = 0.5

_LATEX_BLOCK = re.compile(r"\$\$.*?(\$\$|$)", re.DOTALL)
_CELL_END = re.compile(r"</t[dh]>|</tr>")
_TAG = re.compile(r"<[^>]+>")
_LINE_BREAKS = re.compile(r"\n+")


@dataclass(frozen=True)
class RegionText:
    """Palabras de una parte, el párrafo de cada una y qué lectura se usó.

    ``source`` es ``primary`` o ``none``. ``paragraph_boxes`` es, si se conoce,
    la caja de la imagen de cada párrafo (el bloque de Surya que lo produjo).
    """

    tokens: list[str]
    paragraph_of: list[int]
    source: str
    paragraph_boxes: tuple[Box | None, ...] = ()


def clean(text: str) -> str:
    """Texto plano en una línea: sin HTML de tablas, entidades ni LaTeX."""
    text = _LATEX_BLOCK.sub(" ", text)
    text = _CELL_END.sub("\n", text)
    text = html.unescape(_TAG.sub(" ", text))
    return " ".join(text.split())


def paragraphs(text: str) -> list[list[str]]:
    """Palabras de cada párrafo: el VLM separa los párrafos con saltos de línea."""
    # LaTeX y celdas se tratan antes de partir: un bloque $$ ocupa varias líneas.
    text = _CELL_END.sub("\n", _LATEX_BLOCK.sub(" ", text))
    return [words for part in _LINE_BREAKS.split(text) if (words := clean(part).split())]


def is_loop(tokens: Sequence[str]) -> bool:
    """¿La lectura es un bucle de generación?"""
    grams = [tuple(tokens[i : i + LOOP_NGRAM]) for i in range(len(tokens) - LOOP_NGRAM + 1)]
    return len(grams) >= LOOP_MIN_GRAMS and len(set(grams)) / len(grams) < LOOP_MAX_UNIQUE


def region_text(text: str, paragraph_boxes: Sequence[Box | None] | None = None) -> RegionText:
    """Palabras de una parte, el párrafo de cada una y si la lectura es válida."""
    parts = paragraphs(text)
    tokens = [token for words in parts for token in words]
    if not tokens or is_loop(tokens):
        return RegionText([], [], "none")
    paragraph_of = [index for index, words in enumerate(parts) for _ in words]
    boxes = tuple(paragraph_boxes) if paragraph_boxes is not None and len(paragraph_boxes) == len(parts) else ()
    return RegionText(tokens, paragraph_of, "primary", boxes)
