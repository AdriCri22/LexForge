"""Procesado de las imágenes del banco: una sola lectura por imagen y ejecución.

Leer una página cuesta de segundos a minutos y la usan todas las
comprobaciones (texto, sangría, huecos). :class:`PageProcessor` la calcula la
primera vez que se pide y la reutiliza; si falla, guarda el error y lo devuelve
a quien la pida después sin volver a leer.

La lectura es la de la API pública (``OcrEngine.read``): la suite ve el OCR
como lo ve quien lo usa, una imagen y su Markdown.
"""

from __future__ import annotations

import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field

from framework.catalog import CATALOG, ValidationCatalog
from framework.markdown import MarkdownLine
from ocr import OcrEngine, OcrReader


@dataclass
class ProcessedImage:
    """Lectura de una imagen del banco: el Markdown que devuelve ``OcrEngine.read``."""

    name: str
    is_page: bool
    width: int
    height: int
    markdown: str
    ocr_seconds: float = 0.0
    write_errors: list[str] = field(default_factory=list)

    @property
    def lines(self) -> list[MarkdownLine]:
        """Las líneas con texto del Markdown, en orden de lectura."""
        return MarkdownLine.parse(self.markdown)


class ProcessingFailed(RuntimeError):
    """La lectura de una imagen falló; el mensaje lleva la traza original."""


class PageProcessor:
    """Lee cada imagen una vez por proceso con ``reader`` y avisa a ``on_processed``."""

    def __init__(
        self,
        catalog: ValidationCatalog = CATALOG,
        on_processed: Callable[[ProcessedImage], None] | None = None,
        reader: OcrReader | None = None,
    ) -> None:
        self.catalog = catalog
        self.on_processed = on_processed
        self.reader = reader or OcrEngine()
        self._processed: dict[str, ProcessedImage] = {}
        self._failures: dict[str, str] = {}

    def process(self, name: str) -> ProcessedImage:
        """Lectura de ``images/<name>.png``; la primera vez la calcula y escribe las salidas."""
        if name in self._processed:
            return self._processed[name]
        if name in self._failures:
            raise ProcessingFailed(f"La lectura de {name} ya falló antes:\n{self._failures[name]}")
        try:
            processed = self._read(name)
        except Exception:
            self._failures[name] = traceback.format_exc()
            raise
        self._processed[name] = processed
        if self.on_processed is not None:
            self.on_processed(processed)
        return processed

    def _read(self, name: str) -> ProcessedImage:
        image = self.catalog.load_image(name)
        started = time.perf_counter()
        markdown = self.reader.read(image)
        return ProcessedImage(
            name=name,
            is_page=self.catalog.is_page(name),
            width=image.width,
            height=image.height,
            markdown=markdown,
            ocr_seconds=time.perf_counter() - started,
        )

    def processed(self) -> dict[str, ProcessedImage]:
        return dict(self._processed)

    def failures(self) -> dict[str, str]:
        return dict(self._failures)
