"""Modelos de dominio del conversor: cajas, líneas, páginas, párrafos y opciones."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ConversionError(RuntimeError):
    """Error controlado de conversión de un PDF."""


Box = tuple[float, float, float, float]


class PageKind(Enum):
    NATIVE = "native"
    SCANNED = "scanned"
    MIXED = "mixed"
    EMPTY = "empty"


@dataclass
class Word:
    text: str
    bbox: Box
    conf: float = 1.0


@dataclass
class Line:
    words: list[Word]
    bbox: Box
    size: float = 10.0
    bold: bool = False
    flags: int = 0
    page: int = 0
    source: str = "native"
    group: int = 0
    uid: int = -1
    conf: float = 1.0
    # Atributos añadidos durante el procesamiento
    role: str = ""
    level: int = 0
    title: str = ""
    number: str = ""
    heading: str = ""
    indent: int = 0
    left: float = 0.0
    visual_indent: int = 0
    meta: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return " ".join(w.text for w in self.words if w.text).strip()


@dataclass
class Block:
    lines: list[Line]
    bbox: Box = (0.0, 0.0, 0.0, 0.0)
    kind: str = "text"


@dataclass
class PageProbe:
    index: int = 0
    width: float = 595.0
    height: float = 842.0
    text_chars: int = 0
    alpha_ratio: float = 0.0
    word_count: int = 0
    image_coverage: float = 0.0
    has_images: bool = False
    text_block_count: int = 0


@dataclass
class RawPage:
    index: int
    width: float
    height: float
    blocks: list[Block]
    kind: PageKind = PageKind.NATIVE
    probe: PageProbe | None = None

    def lines(self) -> list[Line]:
        return [line for block in self.blocks for line in block.lines]


@dataclass
class Para:
    text: str
    page: int
    bbox: Box
    size: float = 0.0
    bold: bool = False
    kind: str = "body"          # body | heading | list
    role: str = ""              # title | titulo | capitulo | articulo | ...
    level: int = 0
    title: str = ""
    number: str = ""
    heading: str = ""
    pages: tuple[int, int] = (0, 0)
    meta: dict[str, Any] = field(default_factory=dict)
    indent: int = 0
    left: float = 0.0          # sangría medida respecto al margen de la columna
    visual_indent: int = -1    # nivel deducido de ``left``; -1 = desconocido


@dataclass
class BoilerplateMask:
    remove_line_ids: set[int] = field(default_factory=set)
    index_pages: set[int] = field(default_factory=set)
    repeated_signatures: set[str] = field(default_factory=set)
    stats: Counter[str] = field(default_factory=Counter)


@dataclass
class LegalDoc:
    title: str
    blocks: list[Para] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)


@dataclass
class PipelineOptions:
    style: str = "headings"         # headings | plain
    page_markers: bool = False
    verbose: bool = False
    flat: bool = False
    report: bool = False


@dataclass
class ArticleMatch:
    num: int
    suf: str
    title: str
    body: str
    sub: str = ""


@dataclass(frozen=True)
class HeadingMatch:
    role: str
    level: int
    heading: str = ""
    clears_article: bool = False


@dataclass(frozen=True)
class ArticleLookup:
    article: ArticleMatch
    inferred_item: str = ""


@dataclass(frozen=True)
class ArticleContext:
    text: str
    paragraph: Para
    index: int
    items: Sequence[tuple[Para, str]]
    numbered_articles: dict[int, tuple[int, str]]
    article_numbers: set[int]
    last_article: int | None
    last_list_kind: str
    body_size: float


HEADING_ROLES = {
    "kicker", "municipality", "announcement", "preambulo", "titulo",
    "capitulo", "seccion", "articulo", "disposiciones", "disposicion",
    "anexo", "document", "title",
}


_COUNTED_ROLES = {
    "articulo", "capitulo", "titulo", "seccion", "disposicion", "disposiciones", "anexo",
}
