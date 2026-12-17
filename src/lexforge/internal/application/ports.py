"""Puertos entre el caso de uso y los detalles (PDF, render, progreso).

El caso de uso depende solo de estas abstracciones; los adaptadores concretos
se inyectan en ``lexforge/base.py``.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from lexforge.internal.domain.models import LegalDoc, Line, PageProbe


class PdfPage(Protocol):
    """Página ya abierta por el adaptador de PDF."""

    @property
    def width(self) -> float: ...

    @property
    def height(self) -> float: ...

    def probe(self) -> PageProbe: ...

    def native_lines(self) -> list[Line]: ...


class PdfDocument(Protocol):
    """Documento abierto; el caso de uso no sabe qué librería lo abrió."""

    @property
    def page_count(self) -> int: ...

    @property
    def needs_password(self) -> bool: ...

    def metadata(self) -> Mapping[str, object]: ...

    def page(self, index: int) -> PdfPage: ...

    def close(self) -> None: ...


class DocumentReader(Protocol):
    def open(self, source: Path) -> PdfDocument: ...


class Renderer(Protocol):
    """Presentador del documento: produce el artefacto de salida."""

    def render(self, document: LegalDoc) -> str: ...


class ProgressReporter(Protocol):
    def page(self, position: int, total: int) -> None: ...
